"""Benchmark a profile on real student traffic: replays recorded requests in order, so prompt-cache reuse counts.

  uv run python engine/bench.py                          current profile.json
  uv run python engine/bench.py engine/my-profile.json   a candidate
  --set '{"args+": ["--cache-ram", "256"]}'              change a few settings, "args+" replaces or adds single flags
  --runs original-s12,harvest-kilos-per-orchard-s2       which recorded runs to replay (default: two typical ones)
  --record                                               append the result to engine/results.jsonl
"""
import ctypes
import json
import statistics as st
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

from nightschool.paths import DATA, ENGINE, HARNESSES, read_json
from nightschool.server import Server


class _Mem(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), *[(n, ctypes.c_size_t) for n in
                ("peak_ws", "ws", "a", "b", "c", "d", "commit", "peak_commit")]]


def memory(proc) -> dict:
    """RAM the server used at its peak, what Windows had to reserve for it, and its share of the graphics card."""
    m = _Mem(cb=ctypes.sizeof(_Mem))
    ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(proc._handle)), ctypes.byref(m), m.cb)
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"((Get-Counter '\\GPU Process Memory(pid_{proc.pid}_*)\\Dedicated Usage' -EA SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum).Sum"],
                       capture_output=True, text=True)
    try:
        vram = round(float(r.stdout.strip().replace(",", ".")) / 1048576)
    except ValueError:
        vram = None
    return {"ram_mb": round(m.ws / 1048576), "ram_peak_mb": round(m.peak_ws / 1048576), "commit_peak_mb": round(m.peak_commit / 1048576), "vram_mb": vram}


def merge(prof: dict, change: dict) -> dict:
    """Profile with some settings changed. Flags in "args+" replace the same flag if it is there; a null value removes it."""
    p = {**prof, **{k: v for k, v in change.items() if k != "args+"}}
    a, add = list(p["args"]), change.get("args+", [])
    i = 0
    while i < len(add):
        flag, val = add[i], add[i + 1] if i + 1 < len(add) and (add[i + 1] is None or not str(add[i + 1]).startswith("--")) else ""
        i += 1 if val == "" else 2
        if flag in a:
            j = a.index(flag)
            del a[j:j + (2 if j + 1 < len(a) and not a[j + 1].startswith("-") else 1)]
        if val is not None:
            a += [flag] if val == "" else [flag, str(val)]
    return {**p, "args": a}


def traffic(names: list[str] | None = None) -> list[dict]:
    """Every request of a few recorded runs, with the random seeds they had, so the same model writes the same text again."""
    out = []
    for task in HARNESSES.glob("*/active.json"):
        runs = DATA / "tasks" / task.parent.name / "runs" / read_json(task)["version"]
        for n in names or sorted((p.name for p in runs.iterdir()), key=lambda x: (not x.startswith("original"), x))[1:3]:
            reqs = [o for o in map(json.loads, open(runs / n / "trace.jsonl", encoding="utf8")) if o["kind"] == "model"]
            for i, o in enumerate(reqs):
                out.append({**o, "seed": int(n.rsplit("-s", 1)[1]) * 1000 + i})
    return out


def bench(prof: dict, reqs: list[dict]) -> dict:
    rows = []
    with Server(prof) as s:
        for o in reqs:
            r = s.chat(o["messages"], o["schema"], seed=o["seed"], max_tokens=o["max_tokens"])
            rows.append({**r["timings"], "wall": r["seconds"], "same": r["text"] == o["text"]})
        mem = memory(s.proc)
    new, gen = sum(r["prompt_n"] for r in rows), sum(r["predicted_n"] for r in rows)
    pre, dec = new / sum(r["prompt_ms"] for r in rows) * 1000, gen / sum(r["predicted_ms"] for r in rows) * 1000
    recorded = sum(o["timings"]["predicted_n"] for o in reqs) / len(reqs)
    over = st.mean(max(0.0, r["wall"] - (r["prompt_ms"] + r["predicted_ms"]) / 1000) for r in rows)
    return {"profile": prof["name"], "when": time.strftime("%Y-%m-%d %H:%M"), "requests": len(rows),
            # the same amount of writing for every candidate, so a model that happens to write less does not look faster
            "seconds_per_action": round(st.mean(r["prompt_ms"] for r in rows) / 1000 + recorded / dec + over, 2),
            "median_ttft_ms": round(st.median(r["prompt_ms"] for r in rows)), "prefill_tps": round(pre), "decode_tps": round(dec, 1),
            "cache_hit": round(sum(r.get("cache_n", 0) for r in rows) / (sum(r.get("cache_n", 0) for r in rows) + new), 3),
            "draft_accept": round(sum(r.get("draft_n_accepted", 0) for r in rows) / max(1, sum(r.get("draft_n", 0) for r in rows)), 3),
            "same_text": round(sum(r["same"] for r in rows) / len(rows), 2), **mem}


def option(name: str, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    files = [a for a in sys.argv[1:] if a.endswith(".json") and not a.startswith("{")]
    prof = merge(read_json(Path(files[0]) if files else ENGINE / "profile.json"), json.loads(option("--set", "{}")))
    runs = option("--runs")
    reqs = traffic(runs.split(",") if runs else None)
    if not reqs:
        sys.exit("No recorded student traffic yet. Run a night first.")
    res = bench(prof, reqs)
    print(json.dumps(res, indent=1))
    if "--record" in sys.argv:
        with open(ENGINE / "results.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps({**res, "args": prof["args"]}) + "\n")


if __name__ == "__main__":
    main()
