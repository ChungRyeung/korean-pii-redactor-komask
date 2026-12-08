"""Security enforcement modules: CPU-Only, Socket Guard, Ed25519 Manifest, Ephemeral AES-GCM."""

from __future__ import annotations

from .cpu_guard import enforce_cpu_env, verify_cv2_cpu_only, verify_ort_cpu_only
from .socket_guard import (
    SecurityBlockedError,
    install_runtime_socket_guard,
    validate_local_path,
    validate_non_cloud_sync_path,
)

__all__ = [
    "EphemeralStore",
    "ManifestError",
    "SecurityBlockedError",
    "enforce_cpu_env",
    "generate_keypair",
    "install_runtime_socket_guard",
    "sign_manifest",
    "validate_local_path",
    "validate_non_cloud_sync_path",
    "verify_cv2_cpu_only",
    "verify_manifest",
    "verify_ort_cpu_only",
]


def __getattr__(name: str):
    if name == "EphemeralStore":
        from .ephemeral import EphemeralStore
        return EphemeralStore
    if name in ("ManifestError", "generate_keypair", "sign_manifest", "verify_manifest"):
        from . import manifest
        return getattr(manifest, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
