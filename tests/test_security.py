"""Security Hard-Gate tests (SEC-001, SEC-002, SEC-007, SEC-008, SEC-009, Named Pipe IPC + Job Object)."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from core.orchestrator.ipc import NamedPipeChannel, WindowsJobObject
from core.security.cpu_guard import enforce_cpu_env, verify_cv2_cpu_only, verify_no_gpu_packages_loaded
from core.security.ephemeral import EphemeralStore
from core.security.manifest import ManifestError, generate_keypair, sign_manifest, verify_manifest
from core.security.socket_guard import (
    SecurityBlockedError,
    install_runtime_socket_guard,
    uninstall_runtime_socket_guard,
    validate_local_path,
    validate_non_cloud_sync_path,
)

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_only_guards() -> None:
    enforce_cpu_env(num_threads=2)
    verify_no_gpu_packages_loaded()
    verify_cv2_cpu_only(num_threads=2)


def test_runtime_socket_guard_blocks_inet() -> None:
    install_runtime_socket_guard()
    try:
        with pytest.raises(SecurityBlockedError):
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    finally:
        uninstall_runtime_socket_guard()


def test_unc_url_traversal_and_cloud_sync_blocked(tmp_path: Path) -> None:
    with pytest.raises(SecurityBlockedError):
        validate_local_path(r"\\192.168.1.10\share\secret.pdf")
    with pytest.raises(SecurityBlockedError):
        validate_local_path("https://example.com/file.pdf")
    with pytest.raises(SecurityBlockedError):
        validate_local_path(r"..\outside.pdf")
    with pytest.raises(SecurityBlockedError):
        validate_non_cloud_sync_path(tmp_path / "OneDrive" / "ephemeral")


def test_ed25519_manifest_detects_tampering(tmp_path: Path) -> None:
    res = tmp_path / "model.bin"
    res.write_bytes(b"original-weights-v1")
    priv = tmp_path / "priv.pem"
    pub = tmp_path / "pub.pem"
    pub_pem = generate_keypair(priv, pub)

    m_path = tmp_path / "manifest.json"
    s_path = tmp_path / "manifest.sig"
    sign_manifest(tmp_path, ["model.bin"], priv, m_path, s_path)

    # Valid verification passes
    verify_manifest(tmp_path, m_path, s_path, pub_pem)

    # 1-byte tamper must fail SEC-008
    res.write_bytes(b"original-weights-v2")
    with pytest.raises(ManifestError):
        verify_manifest(tmp_path, m_path, s_path, pub_pem)


def test_ephemeral_aes_gcm_and_startup_sweep(tmp_path: Path) -> None:
    store = EphemeralStore(base_dir=tmp_path / "ephem")
    blob_path = store.write_encrypted(b"sensitive-document-ir-payload")
    assert b"sensitive" not in blob_path.read_bytes()
    dec = store.read_encrypted(blob_path, delete_after_read=True)
    assert dec == b"sensitive-document-ir-payload"
    assert not blob_path.exists()

    # Simulate crashed leftover files
    (store.base_dir / "leftover.ephem").write_bytes(b"x")
    (store.base_dir / "leftover.stage").write_bytes(b"y")
    assert store.startup_sweep() == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Named Pipe & Job Object test")
def test_isolated_worker_named_pipe_and_job_object() -> None:
    server = NamedPipeChannel.create_server()
    job = WindowsJobObject(max_memory_mb=1024)
    proc = None
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "workers.worker_main", "--worker", "nlp", "--pipe", server.pipe_name, "--threads", "2"],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
        )
        job.assign_pid(proc.pid)
        server.accept()

        server.send_frame(json.dumps({"cmd": "PING"}).encode("utf-8"))
        pong = json.loads(server.recv_frame().decode("utf-8"))
        assert pong["ok"] is True
        assert pong["socket_guard"] is True

        server.send_frame(
            json.dumps({"cmd": "SCAN_RULES", "normalized_text": "주민번호 900101-1234567"}).encode("utf-8")
        )
        scan = json.loads(server.recv_frame().decode("utf-8"))
        assert scan["ok"] is True
        assert any(m["entity_type"] == "RRN" for m in scan["matches"])

        server.send_frame(json.dumps({"cmd": "SHUTDOWN"}).encode("utf-8"))
        _ = server.recv_frame()
        proc.wait(timeout=10)
        assert proc.returncode == 0
    finally:
        server.close()
        job.close()
        if proc is not None and proc.poll() is None:
            proc.kill()
