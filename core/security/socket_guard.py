"""SEC-001 / SEC-009: Runtime Python Socket Guard, UNC/URL Blocker, Cloud-Sync Blocker.

NOTE (v1.2 Rev.2):
The Python socket.socket hook is a defense-in-depth / unit-level runtime guard
for Python code only. Native C/C++ DLLs linking directly against ws2_32.dll are
blocked at the OS boundary via Windows Firewall outbound rules and verified via
packet capture (SEC-001).
"""

from __future__ import annotations

import os
import socket
from pathlib import Path
from urllib.parse import urlparse


class SecurityBlockedError(RuntimeError):
    """Raised when an offline/path/security invariant is violated."""


_ORIGINAL_SOCKET = socket.socket
_GUARD_INSTALLED = False

CLOUD_SYNC_MARKERS = (
    "onedrive",
    "google drive",
    "googledrive",
    "dropbox",
    "iclouddrive",
    "naver mybox",
    "mybox",
)


def install_runtime_socket_guard() -> None:
    """Block Python AF_INET / AF_INET6 socket creation unconditionally.

    Safe because LocalPII Worker IPC uses socket-free Win32 pipes / SharedMemory.
    """
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return

    class _BlockedSocket(_ORIGINAL_SOCKET):  # type: ignore[misc,valid-type]
        def __init__(self, family=-1, type=-1, proto=-1, fileno=None):
            if family in (socket.AF_INET, socket.AF_INET6, -1):
                raise SecurityBlockedError(
                    f"SEC-001 runtime socket guard blocked socket creation (family={family})"
                )
            super().__init__(family, type, proto, fileno)

        def connect(self, address):
            raise SecurityBlockedError("SEC-001 runtime socket guard blocked connect()")

        def connect_ex(self, address):
            raise SecurityBlockedError("SEC-001 runtime socket guard blocked connect_ex()")

    socket.socket = _BlockedSocket  # type: ignore[misc]
    _GUARD_INSTALLED = True


def uninstall_runtime_socket_guard() -> None:
    """Test helper only."""
    global _GUARD_INSTALLED
    socket.socket = _ORIGINAL_SOCKET  # type: ignore[misc]
    _GUARD_INSTALLED = False


def validate_local_path(raw_path: str | Path) -> Path:
    """Reject UNC network paths (\\server\\share), URL schemes, and path traversal."""
    s = str(raw_path).strip()
    if not s:
        raise SecurityBlockedError("Empty path is not permitted")

    # Block UNC network shares (\\server\share or //server/share)
    if s.startswith("\\\\") or s.startswith("//"):
        raise SecurityBlockedError(f"SEC-001: UNC remote network path blocked: {s}")

    # Block URL schemes (http://, https://, ftp://, file://, smb://, etc.)
    parsed = urlparse(s)
    if parsed.scheme and len(parsed.scheme) > 1:
        raise SecurityBlockedError(f"SEC-001: URL scheme path blocked: {parsed.scheme}://")

    p = Path(s)
    if ".." in p.parts:
        raise SecurityBlockedError(f"SEC-009: Path traversal component '..' blocked: {s}")

    return p.resolve()


def validate_non_cloud_sync_path(raw_path: str | Path) -> Path:
    """Ensure ephemeral/quarantine paths are never inside OneDrive/Google Drive/Dropbox."""
    resolved = validate_local_path(raw_path)
    resolved_lower = str(resolved).lower()

    for env_key in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer"):
        env_val = os.environ.get(env_key)
        if env_val:
            try:
                env_res = str(Path(env_val).resolve()).lower()
                if resolved_lower == env_res or resolved_lower.startswith(env_res + os.sep):
                    raise SecurityBlockedError(
                        f"SEC-007: Ephemeral/quarantine path cannot reside inside {env_key}"
                    )
            except OSError:
                pass

    parts_lower = [part.lower() for part in resolved.parts]
    for marker in CLOUD_SYNC_MARKERS:
        if any(marker in part for part in parts_lower):
            raise SecurityBlockedError(
                f"SEC-007: Path matches blocked cloud-sync directory marker '{marker}'"
            )

    return resolved
