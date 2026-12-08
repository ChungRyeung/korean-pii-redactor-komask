"""Isolated Subprocess Worker (--worker ping|nlp|vision) over Hardened Win32 Named Pipe.

Enforces CPU-Only environment BEFORE any AI/CV imports and activates Python
AF_INET/AF_INET6 runtime socket guard immediately on startup.
NEVER writes binary IPC frames to stdout (dedicated to PII-free diagnostic logs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from core.security.cpu_guard import enforce_cpu_env, verify_no_gpu_packages_loaded
from core.security.socket_guard import install_runtime_socket_guard


def run_worker(role: str, pipe_name: str, threads: int) -> int:
    enforce_cpu_env(num_threads=threads)
    install_runtime_socket_guard()
    verify_no_gpu_packages_loaded()

    from core.orchestrator.ipc import NamedPipeChannel

    channel = NamedPipeChannel.connect_client(pipe_name)
    try:
        while True:
            try:
                raw = channel.recv_frame()
            except EOFError:
                break
            req = json.loads(raw.decode("utf-8"))
            cmd = req.get("cmd")
            if cmd == "SHUTDOWN":
                channel.send_frame(json.dumps({"ok": True, "cmd": "SHUTDOWN"}).encode("utf-8"))
                break
            if cmd == "PING":
                channel.send_frame(
                    json.dumps({"ok": True, "role": role, "socket_guard": True}).encode("utf-8")
                )
            elif cmd == "SCAN_RULES":
                from detectors.regex.ko_rules import scan_rule_based

                matches = scan_rule_based(
                    req["normalized_text"],
                    is_ocr_source=bool(req.get("is_ocr_source", False)),
                )
                resp = {
                    "ok": True,
                    "matches": [
                        {
                            "entity_type": m.entity_type,
                            "risk_tier": m.risk_tier,
                            "start": m.start,
                            "end": m.end,
                            "confidence": m.confidence,
                        }
                        for m in matches
                    ],
                }
                channel.send_frame(json.dumps(resp, ensure_ascii=False).encode("utf-8"))
            else:
                channel.send_frame(json.dumps({"ok": False, "error": f"Unknown cmd: {cmd}"}).encode("utf-8"))
    finally:
        channel.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalPII isolated CPU-only worker")
    parser.add_argument("--worker", required=True, choices=["vision", "nlp", "ping"])
    parser.add_argument("--pipe", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    return run_worker(args.worker, args.pipe, args.threads)


if __name__ == "__main__":
    raise SystemExit(main())
