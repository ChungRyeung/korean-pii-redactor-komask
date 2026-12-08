"""SEC-008: Ed25519 Signed Manifest & SHA-256 Resource Integrity Verification."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Iterable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


class ManifestError(RuntimeError):
    """Raised when manifest signature or SHA-256 hash verification fails."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_keypair(private_key_path: Path, public_key_path: Path) -> bytes:
    """Generate Ed25519 keypair for local signing and verification."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    public_key_path.parent.mkdir(parents=True, exist_ok=True)

    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    private_key_path.write_bytes(priv_pem)
    public_key_path.write_bytes(pub_pem)
    return pub_pem


def sign_manifest(
    root_dir: Path,
    tracked_relative_paths: Iterable[str],
    private_key_path: Path,
    manifest_path: Path,
    sig_path: Path,
    version: str = "1.2.2",
) -> dict:
    """Hash all tracked models/configs, write canonical manifest.json, and sign with Ed25519."""
    files_map: dict[str, dict[str, int | str]] = {}
    for rel in sorted(set(tracked_relative_paths)):
        norm_rel = rel.replace("\\", "/")
        full_path = (root_dir / norm_rel).resolve()
        if not full_path.is_file():
            raise ManifestError(f"Tracked resource missing during signing: {norm_rel}")
        files_map[norm_rel] = {
            "sha256": sha256_file(full_path),
            "size_bytes": full_path.stat().st_size,
        }

    manifest_obj = {
        "schema_version": version,
        "hash_algorithm": "sha256",
        "files": files_map,
    }
    manifest_bytes = json.dumps(manifest_obj, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8")

    priv = serialization.load_pem_private_key(private_key_path.read_bytes(), password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise ManifestError("Private key is not an Ed25519 key")
    signature = priv.sign(manifest_bytes)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(manifest_bytes)
    sig_path.write_text(base64.b64encode(signature).decode("ascii"), encoding="ascii")
    return manifest_obj


def verify_manifest(
    root_dir: Path,
    manifest_path: Path,
    sig_path: Path,
    public_key_pem: bytes,
) -> dict:
    """Verify Ed25519 signature of manifest.json, then verify SHA-256 of every listed file."""
    if not manifest_path.is_file() or not sig_path.is_file():
        raise ManifestError("SEC-008: Missing manifest.json or manifest.sig")

    manifest_bytes = manifest_path.read_bytes()
    try:
        sig_bytes = base64.b64decode(sig_path.read_text(encoding="ascii").strip())
    except Exception as exc:
        raise ManifestError(f"SEC-008: Malformed manifest.sig encoding: {exc}") from exc

    pub = serialization.load_pem_public_key(public_key_pem)
    if not isinstance(pub, Ed25519PublicKey):
        raise ManifestError("SEC-008: Public key is not Ed25519")

    try:
        pub.verify(sig_bytes, manifest_bytes)
    except InvalidSignature as exc:
        raise ManifestError("SEC-008: Ed25519 manifest signature verification FAILED") from exc

    manifest_obj = json.loads(manifest_bytes.decode("utf-8"))
    files_map = manifest_obj.get("files", {})
    if not isinstance(files_map, dict) or not files_map:
        raise ManifestError("SEC-008: Manifest contains no tracked files")

    for rel, meta in files_map.items():
        full_path = (root_dir / rel).resolve()
        if not full_path.is_file():
            raise ManifestError(f"SEC-008: Tracked resource missing: {rel}")
        actual_hash = sha256_file(full_path)
        if actual_hash != meta.get("sha256"):
            raise ManifestError(f"SEC-008: SHA-256 mismatch for {rel}")

    return manifest_obj
