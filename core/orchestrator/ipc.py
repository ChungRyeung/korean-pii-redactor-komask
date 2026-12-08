"""Socket-free Windows IPC (Hardened Win32 Named Pipe) & Windows Job Object Isolation.

Implements v1.2 Rev.2 Section 3.1:
- NEVER uses stdin/stdout for binary control frames (avoids C/C++ DLL FD-1 corruption).
- Uses dedicated Win32 Named Pipe (`\\\\.\\pipe\\LocalPII_<csprng_128bit>`) with
  PIPE_REJECT_REMOTE_CLIENTS (0x00000008) and nMaxInstances=1.
- Enforces Windows Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE + optional memory cap)
  so child workers are immediately reclaimed by the OS kernel on crash or SIGKILL.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import secrets
import struct
import sys
from typing import Optional

_IS_WIN = sys.platform == "win32"

if _IS_WIN:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    PIPE_ACCESS_DUPLEX = 0x00000003
    PIPE_TYPE_BYTE = 0x00000000
    PIPE_READMODE_BYTE = 0x00000000
    PIPE_WAIT = 0x00000000
    PIPE_REJECT_REMOTE_CLIENTS = 0x00000008
    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    OPEN_EXISTING = 3
    ERROR_PIPE_CONNECTED = 535

    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wt.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wt.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wt.DWORD),
            ("SchedulingClass", wt.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32.CreateNamedPipeW.argtypes = [
        wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_void_p
    ]
    kernel32.CreateNamedPipeW.restype = wt.HANDLE
    kernel32.ConnectNamedPipe.argtypes = [wt.HANDLE, ctypes.c_void_p]
    kernel32.ConnectNamedPipe.restype = wt.BOOL
    kernel32.CreateFileW.argtypes = [
        wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE
    ]
    kernel32.CreateFileW.restype = wt.HANDLE
    kernel32.ReadFile.argtypes = [
        wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p
    ]
    kernel32.ReadFile.restype = wt.BOOL
    kernel32.WriteFile.argtypes = [
        wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p
    ]
    kernel32.WriteFile.restype = wt.BOOL
    kernel32.FlushFileBuffers.argtypes = [wt.HANDLE]
    kernel32.FlushFileBuffers.restype = wt.BOOL
    kernel32.CloseHandle.argtypes = [wt.HANDLE]
    kernel32.CloseHandle.restype = wt.BOOL
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wt.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    kernel32.SetInformationJobObject.restype = wt.BOOL
    kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    kernel32.OpenProcess.restype = wt.HANDLE
    kernel32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wt.BOOL


class WindowsJobObject:
    """Binds child worker processes to a Windows Job Object with KILL_ON_JOB_CLOSE + optional RAM cap."""

    def __init__(self, max_memory_mb: Optional[int] = None) -> None:
        self._handle: Optional[int] = None
        if not _IS_WIN:
            return
        h = kernel32.CreateJobObjectW(None, None)
        if not h:
            raise OSError(f"CreateJobObjectW failed: {ctypes.get_last_error()}")
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if max_memory_mb is not None and max_memory_mb > 0:
            flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY
            info.ProcessMemoryLimit = int(max_memory_mb) * 1024 * 1024
        info.BasicLimitInformation.LimitFlags = flags
        ok = kernel32.SetInformationJobObject(
            h,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            err = ctypes.get_last_error()
            kernel32.CloseHandle(h)
            raise OSError(f"SetInformationJobObject failed: {err}")
        self._handle = int(h)

    def assign_pid(self, pid: int) -> None:
        if not _IS_WIN or self._handle is None:
            return
        proc_h = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
        if not proc_h:
            raise OSError(f"OpenProcess({pid}) failed: {ctypes.get_last_error()}")
        try:
            ok = kernel32.AssignProcessToJobObject(self._handle, proc_h)
            if not ok:
                raise OSError(f"AssignProcessToJobObject({pid}) failed: {ctypes.get_last_error()}")
        finally:
            kernel32.CloseHandle(proc_h)

    def close(self) -> None:
        if _IS_WIN and self._handle is not None:
            kernel32.CloseHandle(self._handle)
            self._handle = None


def _win_write_exact(handle: int, data: bytes) -> None:
    view = memoryview(data)
    total = 0
    n = len(data)
    written = wt.DWORD(0)
    while total < n:
        chunk = bytes(view[total: total + 65536])
        ok = kernel32.WriteFile(handle, chunk, len(chunk), ctypes.byref(written), None)
        if not ok:
            raise OSError(f"Pipe WriteFile failed: {ctypes.get_last_error()}")
        total += int(written.value)
    kernel32.FlushFileBuffers(handle)


def _win_read_exact(handle: int, size: int) -> bytes:
    buf = bytearray()
    read_cnt = wt.DWORD(0)
    while len(buf) < size:
        want = min(65536, size - len(buf))
        chunk = ctypes.create_string_buffer(want)
        ok = kernel32.ReadFile(handle, chunk, want, ctypes.byref(read_cnt), None)
        if not ok or int(read_cnt.value) == 0:
            raise EOFError(f"Pipe ReadFile closed/failed: {ctypes.get_last_error()}")
        buf.extend(chunk.raw[: int(read_cnt.value)])
    return bytes(buf)


class NamedPipeChannel:
    """Length-prefixed binary IPC channel over hardened Win32 Named Pipe (0 sockets)."""

    def __init__(self, pipe_name: str, handle: int) -> None:
        self.pipe_name = pipe_name
        self._handle: Optional[int] = handle

    @classmethod
    def create_server(cls) -> NamedPipeChannel:
        if not _IS_WIN:
            raise NotImplementedError("NamedPipeChannel requires Windows")
        pipe_name = rf"\\.\pipe\LocalPII_{secrets.token_hex(16)}"
        mode = PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS
        h = kernel32.CreateNamedPipeW(
            pipe_name,
            PIPE_ACCESS_DUPLEX,
            mode,
            1,              # nMaxInstances = 1 (single authorized worker)
            1024 * 1024,    # out buffer 1 MB
            1024 * 1024,    # in buffer 1 MB
            30_000,         # default timeout 30s
            None,
        )
        if h == INVALID_HANDLE_VALUE:
            raise OSError(f"CreateNamedPipeW failed: {ctypes.get_last_error()}")
        return cls(pipe_name=pipe_name, handle=int(h))

    def accept(self) -> None:
        assert self._handle is not None
        ok = kernel32.ConnectNamedPipe(self._handle, None)
        if not ok:
            err = ctypes.get_last_error()
            if err != ERROR_PIPE_CONNECTED:
                raise OSError(f"ConnectNamedPipe failed: {err}")

    @classmethod
    def connect_client(cls, pipe_name: str) -> NamedPipeChannel:
        if not _IS_WIN:
            raise NotImplementedError("NamedPipeChannel requires Windows")
        h = kernel32.CreateFileW(
            pipe_name,
            GENERIC_READ | GENERIC_WRITE,
            0,
            None,
            OPEN_EXISTING,
            0,
            None,
        )
        if h == INVALID_HANDLE_VALUE:
            raise OSError(f"CreateFileW({pipe_name}) failed: {ctypes.get_last_error()}")
        return cls(pipe_name=pipe_name, handle=int(h))

    def send_frame(self, payload: bytes) -> None:
        if self._handle is None:
            raise RuntimeError("NamedPipeChannel is closed")
        header = struct.pack(">I", len(payload))
        _win_write_exact(self._handle, header + payload)

    def recv_frame(self) -> bytes:
        if self._handle is None:
            raise RuntimeError("NamedPipeChannel is closed")
        header = _win_read_exact(self._handle, 4)
        (length,) = struct.unpack(">I", header)
        if length > 256 * 1024 * 1024:
            raise ValueError(f"IPC frame exceeds 256MB guard: {length}")
        return _win_read_exact(self._handle, length)

    def close(self) -> None:
        if _IS_WIN and self._handle is not None:
            kernel32.CloseHandle(self._handle)
            self._handle = None
