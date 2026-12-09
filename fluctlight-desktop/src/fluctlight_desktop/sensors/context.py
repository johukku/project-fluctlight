"""Windows foreground window, process name, and user idle-time sensor using pure ctypes."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("dwTime", wintypes.DWORD),
    ]


_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


@dataclass
class DesktopContext:
    app_name: str
    window_title: str
    idle_seconds: float
    hour_of_day: int
    app_switched: bool


class WindowsContextSensor:
    """Lightweight foreground context tracker with zero third-party binary dependencies."""

    def __init__(self) -> None:
        self._last_app: str | None = None

    def _get_idle_seconds(self) -> float:
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not _user32.GetLastInputInfo(ctypes.byref(lii)):
            return 0.0
        now_ms = _kernel32.GetTickCount() & 0xFFFFFFFF
        elapsed_ms = (now_ms - lii.dwTime) & 0xFFFFFFFF
        return float(elapsed_ms) / 1000.0

    def _get_foreground_info(self) -> tuple[str, str]:
        hwnd = _user32.GetForegroundWindow()
        if not hwnd:
            return ("desktop", "Desktop")

        length = _user32.GetWindowTextLengthW(hwnd)
        title = ""
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            _user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()

        pid = wintypes.DWORD(0)
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        app_name = "unknown"
        if pid.value:
            handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
            if handle:
                try:
                    exe_buf = ctypes.create_unicode_buffer(1024)
                    size = wintypes.DWORD(1024)
                    if _kernel32.QueryFullProcessImageNameW(handle, 0, exe_buf, ctypes.byref(size)):
                        app_name = Path(exe_buf.value).name
                finally:
                    _kernel32.CloseHandle(handle)

        if not title:
            title = app_name
        return (app_name, title)

    def read(self) -> DesktopContext:
        app_name, title = self._get_foreground_info()
        idle_sec = self._get_idle_seconds()
        hour = datetime.now().hour
        switched = self._last_app is not None and app_name != self._last_app
        self._last_app = app_name
        return DesktopContext(
            app_name=app_name,
            window_title=title[:140],
            idle_seconds=idle_sec,
            hour_of_day=hour,
            app_switched=switched,
        )
