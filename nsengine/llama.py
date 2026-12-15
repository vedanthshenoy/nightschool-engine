"""Everything that touches llama.cpp: finding its programs, listing devices, running a tool, and running llama-server."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from .paths import WORK, read_json, write_json

EXE = ".exe" if os.name == "nt" else ""
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ToolFailed(RuntimeError):
    pass


def bin_dir() -> Path:
    """Where llama.cpp lives: $NSENGINE_LLAMA_BIN, then the folder `nsengine setup` filled, then PATH."""
    for d in (os.environ.get("NSENGINE_LLAMA_BIN"), (read_json(WORK / "config.json") or {}).get("bin"), WORK / "llama"):
        if d and (Path(d) / f"llama-server{EXE}").exists():
            return Path(d)
    found = shutil.which("llama-server")
    if found:
        return Path(found).parent
    raise SystemExit("llama.cpp not found. Run `nsengine setup`, or set NSENGINE_LLAMA_BIN to the folder with llama-server.")


def tool(name: str) -> Path:
    p = bin_dir() / f"llama-{name}{EXE}"
    if not p.exists():
        raise SystemExit(f"{p.name} is missing from {p.parent}")
    return p


def run(cmd: list, log: Path | None = None, timeout: int | None = None, env: dict | None = None) -> str:
    """Run a llama.cpp program and return everything it printed. The whole output is kept in `log` as well."""
    t = time.time()
    p = subprocess.run([str(x) for x in cmd], capture_output=True, timeout=timeout, creationflags=NO_WINDOW,
                       env={**os.environ, **(env or {})})
    out = (p.stdout + p.stderr).decode("utf8", "replace")
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(out, "utf8")
    if p.returncode:
        raise ToolFailed(f"{Path(str(cmd[0])).name} failed ({p.returncode}):\n{out[-1500:]}")
    if log:
        print(f"  {log.stem}: {time.time() - t:.0f} s", flush=True)
    return out


# ---- devices

_DEV = re.compile(r"^\s*(\w+?\d+):\s*(.+?)\s*\((\d+) MiB,\s*(\d+) MiB free\)", re.M)
INTEGRATED = re.compile(r"(Radeon\(TM\) Graphics|Radeon Graphics|Vega \d|Intel.*(UHD|Iris|Graphics|Arc\(TM\) Graphics)|"
                        r"Adreno|Apple|Mali|\b\d{3}M Graphics)", re.I)


def parse_devices(text: str) -> list[dict]:
    out = []
    for m in _DEV.finditer(text):
        name = m.group(2)
        out.append({"id": m.group(1), "name": name, "total_mb": int(m.group(3)), "free_mb": int(m.group(4)),
                    "backend": re.sub(r"\d+$", "", m.group(1)), "integrated": bool(INTEGRATED.search(name))})
    return out


def devices() -> list[dict]:
    """GPUs llama.cpp can use, with their memory. Integrated GPUs share the laptop's RAM, so their 'VRAM' is not extra memory."""
    try:
        out = run([tool("server"), "--list-devices"], timeout=120)
    except (ToolFailed, subprocess.TimeoutExpired):
        return []
    return parse_devices(out)


# ---- one GPU user at a time

def lock_path() -> Path:
    """Shared with nightschool-harness, so a benchmark never runs while the harness is using the GPU."""
    return Path(os.environ.get("NIGHTSCHOOL_GPU_LOCK", Path.home() / ".nightschool-gpu.lock"))


class GpuBusy(RuntimeError):
    pass


class GpuLock:
    """Freed by the OS if the process dies."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path or lock_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = None

    def __enter__(self):
        self.f = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self.f.close()
            raise GpuBusy(f"another run is using the GPU ({self.path})") from e
        return self

    def __exit__(self, *a):
        if os.name == "nt":
            import msvcrt
            self.f.seek(0)
            msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
        self.f.close()


# ---- server

class Server:
    """llama-server from a profile: {"model", "server"?, "port", "ctx", "args", "env", "sampling"}. Relative paths are taken from
    the profile file's folder."""

    def __init__(self, profile: dict, root: Path | None = None, log: Path | None = None, lock: bool = True):
        self.p, self.root = profile, Path(root or WORK)
        self.url = f"http://127.0.0.1:{profile.get('port', 8177)}"
        self.proc, self.log = None, Path(log or WORK / "server.log")
        self.lock = GpuLock() if lock else None

    def _path(self, key: str, default: Path) -> Path:
        v = self.p.get(key)
        if not v:
            return default
        p = Path(v)
        return p if p.is_absolute() else self.root / p

    def __enter__(self):
        if self.lock:
            self.lock.__enter__()
        try:
            self.start()
        except BaseException:
            self.__exit__()
            raise
        return self

    def start(self):
        model = self._path("model", Path("?"))
        if not model.exists():
            raise FileNotFoundError(f"model missing: {model}")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.logf = open(self.log, "wb")
        cmd = [str(self._path("server", tool("server"))), "-m", str(model), "-c", str(self.p.get("ctx", 8192)), "--host", "127.0.0.1",
               "--port", str(self.p.get("port", 8177)), *self.p.get("args", [])]
        self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     env={**os.environ, **self.p.get("env", {})}, creationflags=NO_WINDOW)
        end = time.time() + 300
        while time.time() < end:
            if self.proc.poll() is not None:
                raise ToolFailed("llama-server exited:\n" + self.log.read_text("utf8", "replace")[-2500:])
            try:
                if json.load(urllib.request.urlopen(self.url + "/health", timeout=3)).get("status") == "ok":
                    return
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.5)
        raise ToolFailed("llama-server did not become ready in 300 s")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "logf", None):
            self.logf.close()

    def __exit__(self, *a):
        self.stop()
        if self.lock and self.lock.f and not self.lock.f.closed:
            self.lock.__exit__()

    def chat(self, messages: list[dict], schema: dict | None = None, *, seed: int = 0, max_tokens: int = 512, timeout: int = 600) -> dict:
        body = {"messages": messages, "max_tokens": max_tokens, "seed": seed, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False}, **self.p.get("sampling", {})}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t = time.time()
        r = json.load(urllib.request.urlopen(req, timeout=timeout))
        c = r["choices"][0]
        return {"text": c["message"].get("content") or "", "finish": c["finish_reason"], "seconds": time.time() - t,
                "usage": r.get("usage", {}), "timings": r.get("timings", {})}


def server_memory(proc) -> dict:
    """RAM the server holds now and at its peak. On Windows also the commit charge and its dedicated GPU memory."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Mem(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), *[(n, ctypes.c_size_t) for n in
                        ("peak_ws", "ws", "a", "b", "c", "d", "commit", "peak_commit")]]
        m = Mem(cb=ctypes.sizeof(Mem))
        ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(proc._handle)), ctypes.byref(m), m.cb)
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            f"((Get-Counter '\\GPU Process Memory(pid_{proc.pid}_*)\\Dedicated Usage' -EA SilentlyContinue).CounterSamples"
                            " | Measure-Object CookedValue -Sum).Sum"], capture_output=True, text=True, creationflags=NO_WINDOW)
        try:
            vram = round(float(r.stdout.strip().replace(",", ".")) / 1048576)
        except ValueError:
            vram = None
        return {"ram_mb": round(m.ws / 1048576), "ram_peak_mb": round(m.peak_ws / 1048576), "commit_peak_mb": round(m.peak_commit / 1048576),
                "vram_mb": vram}
    try:
        s = Path(f"/proc/{proc.pid}/status").read_text()
        kb = lambda k: int(re.search(rf"{k}:\s+(\d+)", s).group(1))
        return {"ram_mb": kb("VmRSS") // 1024, "ram_peak_mb": kb("VmHWM") // 1024}
    except (OSError, AttributeError):
        return {}


# ---- setup: download a llama.cpp release

def release_asset(names: list[str], system: str, machine: str, gpu_vendors: set[str]) -> str | None:
    """Pick the build for this machine. NVIDIA gets CUDA, everything else Vulkan, which runs on AMD, Intel and NVIDIA alike."""
    arch = "arm64" if machine.lower() in ("arm64", "aarch64") else "x64"
    if system == "Darwin":
        want = [f"macos-{arch}"]
    elif system == "Windows":
        want = ([f"win-cuda-13.5-{arch}", f"win-cuda-12.4-{arch}"] if "nvidia" in gpu_vendors else []) + [f"win-vulkan-{arch}", f"win-cpu-{arch}"]
    else:
        want = ([f"ubuntu-cuda-13.5-{arch}", f"ubuntu-cuda-12.8-{arch}"] if "nvidia" in gpu_vendors else []) + [f"ubuntu-vulkan-{arch}", f"ubuntu-{arch}"]
    for w in want:
        for n in names:
            if n.startswith("llama-") and re.search(rf"-bin-{re.escape(w)}\.(zip|tar\.gz)$", n):
                return n
    return None


def setup(dest: Path | None = None, gpu_vendors: set[str] | None = None) -> Path:
    dest = Path(dest or WORK / "llama")
    rel = json.load(urllib.request.urlopen(urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", headers={"User-Agent": "nsengine"}), timeout=60))
    rel = next(r for r in rel if r["tag_name"].startswith("b") and len(r["assets"]) > 10)
    assets = {a["name"]: a["browser_download_url"] for a in rel["assets"]}
    name = release_asset(list(assets), platform.system(), platform.machine(), gpu_vendors or set())
    if not name:
        raise SystemExit(f"No llama.cpp build for {platform.system()} {platform.machine()} in {rel['tag_name']}")
    todo = [name] + ([c for c in assets if c.startswith("cudart-") and name.split("-bin-")[1] in c] if "cuda" in name else [])
    dest.mkdir(parents=True, exist_ok=True)
    for n in todo:
        arc = WORK / "downloads" / n
        download(assets[n], arc)
        if n.endswith(".zip"):
            with zipfile.ZipFile(arc) as z:
                z.extractall(dest)
        else:
            with tarfile.open(arc) as t:
                t.extractall(dest, filter="data")
    for p in list(dest.rglob(f"llama-server{EXE}")):  # some archives have a top folder: flatten it
        if p.parent != dest:
            for f in p.parent.iterdir():
                shutil.move(str(f), dest / f.name)
    cfg = read_json(WORK / "config.json") or {}
    write_json(WORK / "config.json", {**cfg, "bin": str(dest), "llama_release": rel["tag_name"]})
    print(f"llama.cpp {rel['tag_name']} ({name}) in {dest}")
    return dest


def download(url: str, dest: Path, size: int | None = None) -> Path:
    """Resumable download with a progress line. A finished file of the right size is not fetched again."""
    dest = Path(dest)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "nsengine", **({"Range": f"bytes={have}-"} if have else {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        if have and r.status != 206:
            have = 0
        total = have + int(r.headers.get("Content-Length", 0) or 0)
        t, last = time.time(), 0.0
        with open(part, "ab" if have else "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                have += len(chunk)
                if time.time() - last > 5 and sys.stdout.isatty():
                    last = time.time()
                    print(f"\r  {dest.name}: {have / 1e9:.2f}/{total / 1e9:.2f} GB, {have / 1e6 / max(1e-3, last - t):.0f} MB/s", end="", flush=True)
    os.replace(part, dest)
    if sys.stdout.isatty():
        print()
    return dest
