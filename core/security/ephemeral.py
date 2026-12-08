"""SEC-007: Memory-resident AES-256-GCM Ephemeral Spillover (>50MB) & Startup Sweep.

If a process is force-killed (SIGKILL / Task Manager), the in-memory session key
vanishes permanently, leaving any >50MB encrypted spillover file undecryptable,
and the next Orchestrator startup sweeps all residual files automatically.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .socket_guard import validate_non_cloud_sync_path


class EphemeralStore:
    SPILLOVER_THRESHOLD_BYTES = 50 * 1024 * 1024  # 50 MB

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        candidates: list[Path] = []
        if base_dir is not None:
            candidates.append(base_dir)
        else:
            local_app_data = os.environ.get("LOCALAPPDATA")
            if local_app_data:
                candidates.append(Path(local_app_data) / "LocalPII" / "ephemeral")
            candidates.append(Path.cwd() / ".localpii_ephemeral")

        chosen: Optional[Path] = None
        last_err: Optional[Exception] = None
        for cand in candidates:
            validated = validate_non_cloud_sync_path(cand)
            try:
                validated.mkdir(parents=True, exist_ok=True)
                chosen = validated
                break
            except PermissionError as exc:
                last_err = exc
                continue
        if chosen is None:
            raise last_err or PermissionError("Unable to initialize non-cloud ephemeral directory")
        self.base_dir = chosen
        # Volatile 256-bit key held exclusively in RAM
        self._key = AESGCM.generate_key(bit_length=256)
        self._aesgcm = AESGCM(self._key)

    def startup_sweep(self) -> int:
        """Delete any leftover encrypted spillover or incomplete staging files from prior crashes."""
        removed = 0
        if not self.base_dir.exists():
            return 0
        for item in self.base_dir.iterdir():
            if item.is_file() and (item.suffix in (".ephem", ".stage", ".tmp")):
                try:
                    item.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        return removed

    def write_encrypted(self, payload: bytes) -> Path:
        nonce = secrets.token_bytes(12)
        ciphertext = self._aesgcm.encrypt(nonce, payload, associated_data=b"LocalPII-v1.2")
        out_path = self.base_dir / f"{secrets.token_hex(16)}.ephem"
        out_path.write_bytes(nonce + ciphertext)
        return out_path

    def read_encrypted(self, path: Path, delete_after_read: bool = True) -> bytes:
        blob = path.read_bytes()
        if len(blob) < 28:
            raise ValueError("Corrupted ephemeral blob")
        nonce, ciphertext = blob[:12], blob[12:]
        try:
            return self._aesgcm.decrypt(nonce, ciphertext, associated_data=b"LocalPII-v1.2")
        finally:
            if delete_after_read:
                path.unlink(missing_ok=True)

    def make_staging_path(self, suffix: str) -> Path:
        clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
        return self.base_dir / f"{secrets.token_hex(16)}{clean_suffix}.stage"
