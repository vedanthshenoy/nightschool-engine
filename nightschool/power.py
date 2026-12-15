"""Is the laptop fit for an overnight run, and keep it awake during one."""
from __future__ import annotations

import ctypes


class _Power(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte), ("r", ctypes.c_ubyte),
                ("t", ctypes.c_ulong), ("ft", ctypes.c_ulong)]


class _Mem(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), *[(n, ctypes.c_ulonglong) for n in
                ("total", "avail", "tp", "ap", "tv", "av", "ext")]]


def on_ac() -> bool:
    p = _Power()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return p.ac != 0  # 255 = unknown: do not block on it


def memory_mb() -> tuple[int, int]:
    """(free RAM, free commit). Commit is RAM plus page file, and is what "out of memory" on Windows really means."""
    m = _Mem(len=ctypes.sizeof(_Mem))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.avail / 1048576), int(m.ap / 1048576)


def preflight(min_ram: int = 1300, min_commit: int = 5800) -> list[str]:
    """Limits come from measurement: the server uses about 1 GB of RAM and reserves up to 5 GB, the sandbox needs the rest."""
    out = []
    if not on_ac():
        out.append("The laptop is on battery. Plug it in.")
    ram, commit = memory_mb()
    if ram < min_ram or commit < min_commit:
        out.append(f"Not enough memory: {ram} MB RAM free (needs {min_ram}), {commit} MB including page file (needs {min_commit}). "
                   "Close your browser and other apps.")
    return out


class Awake:
    """Stops Windows from sleeping while active. The screen may still turn off."""

    def __enter__(self):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    def __exit__(self, *a):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
