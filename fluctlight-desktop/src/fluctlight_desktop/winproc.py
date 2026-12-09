"""Small Win32 process helpers (ctypes only, no extra dependency).

Used by the single-instance lock and the Ollama runner RAM watchdog. Every function degrades to an empty /
neutral answer on non-Windows systems or when access is denied.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
from ctypes import wintypes
from dataclasses import dataclass

IS_WINDOWS = sys.platform == "win32"
CREATE_NO_WINDOW = 0x08000000
ERROR_ALREADY_EXISTS = 183
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010
TH32CS_SNAPPROCESS = 0x00000002


@dataclass
class ProcInfo:
    pid: int
    ppid: int
    name: str


if IS_WINDOWS:
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    _k32.CreateMutexW.restype = wintypes.HANDLE
    _k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    _psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]


def list_processes() -> list[ProcInfo]:
    if not IS_WINDOWS:
        return []
    snap = _k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == wintypes.HANDLE(-1).value:
        return []
    out: list[ProcInfo] = []
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = _k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            out.append(ProcInfo(int(entry.th32ProcessID), int(entry.th32ParentProcessID), str(entry.szExeFile)))
            ok = _k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _k32.CloseHandle(snap)
    return out


def image_path(pid: int) -> str:
    if not IS_WINDOWS:
        return ""
    h = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(1024)
        if _k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return buf.value
        return ""
    finally:
        _k32.CloseHandle(h)


def working_set_mb(pid: int) -> float:
    if not IS_WINDOWS:
        return 0.0
    h = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid))
    if not h:
        return 0.0
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        if _psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / 2**20
        return 0.0
    finally:
        _k32.CloseHandle(h)


def descendants(pid: int, procs: list[ProcInfo] | None = None) -> list[int]:
    procs = procs if procs is not None else list_processes()
    children: dict[int, list[int]] = {}
    for p in procs:
        children.setdefault(p.ppid, []).append(p.pid)
    out, stack = [], [int(pid)]
    while stack:
        cur = stack.pop()
        for c in children.get(cur, []):
            if c not in out and c != pid:
                out.append(c)
                stack.append(c)
    return out


def tree_working_set_mb(pid: int) -> float:
    procs = list_processes()
    return working_set_mb(pid) + sum(working_set_mb(c) for c in descendants(pid, procs))


def ancestors(pid: int) -> list[int]:
    by_pid = {p.pid: p for p in list_processes()}
    out, cur = [], by_pid.get(int(pid))
    while cur is not None and cur.ppid and cur.ppid not in out and len(out) < 32:
        out.append(cur.ppid)
        cur = by_pid.get(cur.ppid)
    return out


def listening_pids(port: int) -> list[int]:
    """PIDs listening on a local TCP port (netstat; no admin rights needed)."""
    if not IS_WINDOWS:
        return []
    try:
        res = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=10,
                             creationflags=CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return []
    pids = set()
    pat = re.compile(rf"^\s*TCP\s+\S+:{int(port)}\s+\S+\s+LISTENING\s+(\d+)\s*$", re.I)
    for line in res.stdout.splitlines():
        m = pat.match(line)
        if m:
            pids.add(int(m.group(1)))
    return sorted(pids)


def kill_tree(pid: int) -> bool:
    if not IS_WINDOWS:
        return False
    try:
        res = subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, text=True,
                             timeout=15, creationflags=CREATE_NO_WINDOW)
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def python_command_lines() -> list[tuple[int, str]]:
    """(pid, command line) of running python processes (one CIM query, ~1 s; startup only)."""
    if not IS_WINDOWS:
        return []
    cmd = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='pythonw.exe'\" | "
           "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
    try:
        res = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", cmd],
                             capture_output=True, text=True, timeout=20, creationflags=CREATE_NO_WINDOW)
        data = json.loads(res.stdout or "[]")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return []
    if isinstance(data, dict):
        data = [data]
    return [(int(d.get("ProcessId", 0)), str(d.get("CommandLine") or "")) for d in data if isinstance(d, dict)]


class NamedMutex:
    """Windows named mutex; `acquired` is False when another process already holds the name."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.handle = None
        self.acquired = True
        if IS_WINDOWS:
            h = _k32.CreateMutexW(None, False, name)
            err = ctypes.get_last_error()
            if not h:
                self.acquired = False
                return
            self.handle = h
            self.acquired = err != ERROR_ALREADY_EXISTS

    def release(self) -> None:
        if self.handle:
            _k32.CloseHandle(self.handle)
            self.handle = None


def current_pid() -> int:
    return os.getpid()
