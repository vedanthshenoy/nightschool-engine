"""What this computer has: RAM and how fast it is, the CPU, and the GPUs llama.cpp can use."""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess

from . import llama
from .paths import WORK, read_json

# Memory bandwidth in GB/s from the spec sheets. Used only until `nsengine bench` has measured the real number on this machine.
GPU_BANDWIDTH = [
    (r"RTX 5090", 1792), (r"RTX 5080", 960), (r"RTX 5070 Ti", 896), (r"RTX 5070", 672), (r"RTX 5060", 448),
    (r"RTX 4090 Laptop", 576), (r"RTX 4090", 1008), (r"RTX 4080 Laptop", 432), (r"RTX 4080", 717), (r"RTX 4070 Laptop", 256),
    (r"RTX 4070", 504), (r"RTX 4060 Laptop", 256), (r"RTX 4060", 272), (r"RTX 4050", 192),
    (r"RTX 3090", 936), (r"RTX 3080 Laptop", 448), (r"RTX 3080", 760), (r"RTX 3070 Laptop", 448), (r"RTX 3070", 448),
    (r"RTX 3060 Laptop", 336), (r"RTX 3060", 360), (r"RTX 3050", 192), (r"RTX 20[67]0", 336), (r"GTX 1660", 288), (r"GTX 1650", 128),
    (r"RX 7900", 800), (r"RX 7800", 624), (r"RX 7700", 432), (r"RX 7600M", 256), (r"RX 7600", 288), (r"RX 6800M", 384),
    (r"RX 6700M", 320), (r"RX 6600M", 224), (r"RX 6600", 224), (r"RX 6500", 144), (r"RX 5600M", 288), (r"RX 5500M", 224),
    (r"RX 5500", 224), (r"Arc.*A770", 560), (r"Arc.*A750", 512), (r"Arc.*A370M", 112), (r"Arc.*B580", 456),
    (r"M4 Max", 546), (r"M4 Pro", 273), (r"M4", 120), (r"M3 Max", 400), (r"M3 Pro", 150), (r"M3", 100), (r"M2 Ultra", 800),
    (r"M2 Max", 400), (r"M2 Pro", 200), (r"M2", 100), (r"M1 Ultra", 800), (r"M1 Max", 400), (r"M1 Pro", 200), (r"M1", 68),
]


def _ps(cmd: str):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd + " | ConvertTo-Json"], capture_output=True, text=True,
                       creationflags=llama.NO_WINDOW)
    try:
        v = json.loads(r.stdout or "null")
    except json.JSONDecodeError:
        return []
    return v if isinstance(v, list) else [v] if v else []


def memory() -> dict:
    """Total and available RAM in MB, and how fast it should be: transfers per second x 8 bytes x channels."""
    out: dict = {}
    if os.name == "nt":
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), *[(n, ctypes.c_ulonglong) for n in
                        ("total", "avail", "tp", "ap", "tv", "av", "ext")]]
        m = M(len=ctypes.sizeof(M))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        out = {"total_mb": m.total // 1048576, "available_mb": m.avail // 1048576, "commit_free_mb": m.ap // 1048576}
        mods = _ps("Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,Speed,ConfiguredClockSpeed,BankLabel,SMBIOSMemoryType")
        if mods:
            speed = max(int(x.get("ConfiguredClockSpeed") or x.get("Speed") or 0) for x in mods)
            banks = {re.sub(r".*(CHANNEL\s*\w).*", r"\1", str(x.get("BankLabel") or ""), flags=re.I).upper() for x in mods}
            channels = len(banks) if all("CHANNEL" in b for b in banks) else min(2, len(mods))
            kind = {26: "DDR4", 34: "DDR5", 35: "LPDDR5", 30: "LPDDR4"}.get(int(mods[0].get("SMBIOSMemoryType") or 0), "")
            out.update({"modules": len(mods), "channels": channels, "mts": speed, "kind": kind, "bandwidth_gbps": round(speed * 8 * channels / 1000, 1)})
    elif platform.system() == "Darwin":
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout or 0)
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = 16384 if platform.machine() == "arm64" else 4096
        free = sum(int(n) for k, n in re.findall(r"Pages (free|inactive|speculative):\s+(\d+)", vm)) * page
        out = {"total_mb": total // 1048576, "available_mb": free // 1048576}
    else:
        info = dict(re.findall(r"^(\w+):\s+(\d+)", open("/proc/meminfo").read(), re.M))
        out = {"total_mb": int(info.get("MemTotal", 0)) // 1024, "available_mb": int(info.get("MemAvailable", 0)) // 1024}
    return out


def cpu() -> dict:
    name = platform.processor()
    if os.name == "nt":
        p = _ps("Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors")
        if p:
            return {"name": p[0]["Name"].strip(), "cores": p[0]["NumberOfCores"], "threads": p[0]["NumberOfLogicalProcessors"]}
    elif platform.system() == "Linux":
        txt = open("/proc/cpuinfo").read()
        m = re.search(r"model name\s*:\s*(.+)", txt)
        name = m.group(1) if m else name
        cores = len(set(re.findall(r"core id\s*:\s*(\d+)", txt))) or None
        return {"name": name, "cores": cores, "threads": os.cpu_count()}
    elif platform.system() == "Darwin":
        name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return {"name": name, "cores": None, "threads": os.cpu_count()}


def gpu_bandwidth(name: str) -> int | None:
    for rx, gbps in GPU_BANDWIDTH:
        if re.search(rx, name, re.I):
            return gbps
    return None


def scan(list_devices: bool = True) -> dict:
    """The facts `pick` works from. Measured speeds from earlier benchmarks on this machine replace the spec-sheet numbers."""
    mem, c = memory(), cpu()
    measured = (read_json(WORK / "measured.json") or {})
    gpus = []
    for d in (llama.devices() if list_devices else []):
        bw = gpu_bandwidth(d["name"])
        if d["integrated"]:
            bw = mem.get("bandwidth_gbps")
        m = measured.get(d["name"])
        gpus.append({**d, "bandwidth_gbps": m["effective_gbps"] if m else bw, "bandwidth_from": "measured" if m else "spec" if bw else "unknown"})
    cm = measured.get("CPU")
    return {"os": f"{platform.system()} {platform.release()}", "cpu": c, "memory": mem, "gpus": gpus,
            "cpu_effective_gbps": cm["effective_gbps"] if cm else None}


def summary(s: dict) -> str:
    m, c = s["memory"], s["cpu"]
    L = [f"CPU      {c['name']} ({c.get('cores') or '?'} cores, {c.get('threads') or '?'} threads)",
         f"RAM      {m['total_mb'] / 1024:.1f} GB total, {m['available_mb'] / 1024:.1f} GB free now"
         + (f", {m.get('kind', '')} {m['mts']} MT/s x {m['channels']} channel{'s' if m['channels'] > 1 else ''} = {m['bandwidth_gbps']} GB/s"
            if m.get("mts") else "")]
    if m.get("channels") == 1 and m.get("modules") == 1:
        L.append("         single channel: a second memory module would double CPU and integrated-GPU speed for models")
    for g in s["gpus"]:
        kind = "integrated, shares RAM" if g["integrated"] else "dedicated"
        bw = f", {g['bandwidth_gbps']} GB/s ({g['bandwidth_from']})" if g.get("bandwidth_gbps") else ""
        L.append(f"GPU      {g['id']}: {g['name']} ({kind}), {g['total_mb'] / 1024:.1f} GB, {g['free_mb'] / 1024:.1f} GB free{bw}")
    if not s["gpus"]:
        L.append("GPU      none that llama.cpp can use: models run on the CPU")
    return "\n".join(L)
