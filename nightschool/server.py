"""Start llama-server from engine/profile.json and talk to it. The profile is the only contract with the engine track."""
from __future__ import annotations

import json
import msvcrt
import os
import subprocess
import time
import urllib.error
import urllib.request

from .paths import DATA, ENGINE, read_json


class GpuBusy(RuntimeError):
    pass


class ServerDown(RuntimeError):
    """The engine failed, not the student. Such an attempt must never be scored."""


class GpuLock:
    """One GPU user at a time: the night loop or the engine benchmarks. Freed by the OS if the process dies."""

    def __init__(self):
        DATA.mkdir(parents=True, exist_ok=True)
        self.f = open(DATA / "gpu.lock", "a+")

    def __enter__(self):
        try:
            self.f.seek(0)
            msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            self.f.close()
            raise GpuBusy("another nightschool run or benchmark is using the GPU") from e
        return self

    def __exit__(self, *a):
        self.f.seek(0)
        msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        self.f.close()


class Server:
    def __init__(self, profile: dict | None = None):
        self.p = profile or read_json(ENGINE / "profile.json")
        self.url = f"http://127.0.0.1:{self.p['port']}"
        self.ctx = self.p["ctx"]
        self.proc = None
        self.lock = GpuLock()

    def __enter__(self):
        self.lock.__enter__()
        try:
            self._start()
        except BaseException:
            self.__exit__()
            raise
        return self

    def _start(self):
        model = ENGINE / self.p["model"]
        if not model.exists():
            raise FileNotFoundError(f"student model missing: {model}")
        log = DATA / "server.log"
        self.logf = open(log, "wb")
        cmd = [str(ENGINE / self.p["server"]), "-m", str(model), "-c", str(self.ctx), "--host", "127.0.0.1",
               "--port", str(self.p["port"]), *self.p["args"]]
        self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     env={**os.environ, **self.p.get("env", {})},
                                     creationflags=subprocess.CREATE_NO_WINDOW)
        end = time.time() + 240
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited:\n" + log.read_text("utf8", "replace")[-2500:])
            try:
                if json.load(urllib.request.urlopen(self.url + "/health", timeout=3)).get("status") == "ok":
                    return
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.5)
        raise RuntimeError("llama-server did not become ready in 240 s")

    def _stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "logf", None):
            self.logf.close()

    def __exit__(self, *a):
        self._stop()
        self.lock.__exit__()

    def restart(self):
        self._stop()
        time.sleep(5)
        self._start()

    def chat(self, messages: list[dict], schema: dict | None = None, *, seed: int = 0, max_tokens: int = 1024,
             timeout: int = 600, temperature: float | None = None) -> dict:
        body = {"messages": messages, "max_tokens": max_tokens, "seed": seed, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False}, **self.p.get("sampling", {})}
        if temperature is not None:
            body["temperature"] = temperature
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}
        for tries in range(3):
            req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            t = time.time()
            try:
                r = json.load(urllib.request.urlopen(req, timeout=timeout))
                break
            except urllib.error.HTTPError as e:
                err = f"llama-server {e.code}: {e.read().decode('utf8', 'replace')[:800]}"
                if e.code < 500:  # our request was bad, for example too long: that counts against the attempt
                    raise RuntimeError(err) from e
            except OSError as e:
                err = f"llama-server did not answer: {e}"
            if tries < 2:
                try:
                    self.restart()
                except (RuntimeError, OSError) as e:
                    err += f"; restart failed: {str(e)[-300:]}"
        else:
            raise ServerDown(err)
        c = r["choices"][0]
        return {"text": c["message"].get("content") or "", "finish": c["finish_reason"], "seconds": time.time() - t,
                "usage": r.get("usage", {}), "timings": r.get("timings", {})}
