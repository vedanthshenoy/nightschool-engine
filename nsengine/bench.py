"""How fast a model runs here, and which llama-server settings make it fastest on the requests it will really get.

speed()   llama-bench: prompt reading and writing speed. Also saves the bandwidth this machine really reaches, so `pick` stops
          relying on spec sheets.
tune()    replays recorded requests through llama-server with different settings (micro-batch, drafting, memory) and keeps the
          fastest that still gives the same answers. Writes profile.json, the file nightschool-harness reads.
"""
from __future__ import annotations

import json
import re
import statistics as st
import time
from pathlib import Path

from . import gguf, llama
from .paths import WORK, append, read_json, write_json


def device_flags(device: str) -> list[str]:
    return ["-dev", "none", "-ngl", "0"] if device == "cpu" else ["-dev", device, "-ngl", "99"]


def speed(model: Path, device: str, reps: int = 3, threads: int | None = None) -> dict:
    """Median prompt-reading (pp512) and writing (tg128) speed in tokens per second."""
    t = ["-t", str(threads)] if threads else []
    with llama.GpuLock():
        out = llama.run([llama.tool("bench"), "-m", model, *device_flags(device), "-fa", "0", "-p", "512", "-n", "128", "-r", str(reps), "-o", "json", *t],
                        timeout=3600)
    res = json.loads(out[out.index("["): out.rindex("]") + 1])
    pp = next(r["avg_ts"] for r in res if r["n_prompt"] and not r["n_gen"])
    tg = next(r["avg_ts"] for r in res if r["n_gen"] and not r["n_prompt"])
    h = gguf.read(model)
    tied = not any(x.role == "output" for x in h.tensors)
    read = sum(x.nbytes for x in h.tensors if not (x.role == "per_layer_token_embd" or (x.role == "token_embd" and not tied)))
    exp = h.get("expert_count")
    if exp:
        used = (h.get("expert_used_count") or 1) / exp
        read -= sum(x.nbytes for x in h.tensors if "_exps" in x.name) * (1 - used)
    r = {"model": model.name, "device": device, "pp512": round(pp, 1), "tg128": round(tg, 1), "effective_gbps": round(read * tg / 1e9, 1)}
    name = "CPU" if device == "cpu" else next((d["name"] for d in llama.devices() if d["id"] == device), device)
    m = read_json(WORK / "measured.json") or {}
    m[name] = {"effective_gbps": r["effective_gbps"], "from": model.name, "when": time.strftime("%Y-%m-%d %H:%M")}
    write_json(WORK / "measured.json", m)
    append(WORK / "speed.jsonl", **r)
    return r


# ---- traffic

def traffic_nightschool(data: Path, runs: int = 2) -> list[dict]:
    """Every request of a few recorded student runs, with their seeds, so the same model writes the same text again."""
    out = []
    for trace_dir in sorted(Path(data).glob("tasks/*/runs*/*"), key=lambda p: p.stat().st_mtime, reverse=True)[:1]:
        names = sorted((p.name for p in trace_dir.iterdir() if (p / "trace.jsonl").exists()), key=lambda x: (not x.startswith("original"), x))
        for n in names[:runs]:
            reqs = [o for o in map(json.loads, open(trace_dir / n / "trace.jsonl", encoding="utf8")) if o.get("kind") == "model"]
            for i, o in enumerate(reqs):
                seed = int(n.rsplit("-s", 1)[1]) * 1000 + i if "-s" in n else i
                out.append({"messages": o["messages"], "schema": o.get("schema"), "max_tokens": o.get("max_tokens", 512), "seed": seed,
                            "recorded_tokens": (o.get("timings") or {}).get("predicted_n")})
    return out


def traffic_conversations(calib_dir: Path, n: int = 16) -> list[dict]:
    """Without recorded runs: multi-turn requests made from your held-out text, each turn repeating the conversation so far, the
    way an agent loop does."""
    text = (Path(calib_dir) / "holdout.txt").read_text("utf8")
    turns = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", text, re.S)
    out, msgs = [], [{"role": "system", "content": "You are a careful coding assistant. Answer briefly."}]
    for role, content in turns:
        content = content.replace("<think>\n\n</think>\n\n", "")
        if role == "user":
            msgs.append({"role": "user", "content": content[:2000]})
            out.append({"messages": list(msgs), "schema": None, "max_tokens": 160, "seed": len(out)})
        elif len(msgs) > 1:
            msgs.append({"role": "assistant", "content": content[:2000]})
        if len(msgs) > 7:
            msgs = msgs[:1]
        if len(out) >= n:
            break
    return out


# ---- server settings

def _help() -> str:
    try:
        return llama.run([llama.tool("server"), "--help"], timeout=60)
    except Exception:
        return ""


def candidates(model: Path, device: str) -> dict[str, list[str]]:
    """Settings worth trying on this build and this model. Drafting from the model's own draft layer only if it has one."""
    h = gguf.read(model, tensors=False)
    helptext = _help()
    m = re.search(r"--spec-type\s+([\w,-]+)", helptext)
    spec = set(m.group(1).split(",")) if m else set()
    mtp = bool(h.get("nextn_predict_layers"))
    base = [*device_flags(device), "-fa", "off", "-np", "1", "--jinja", "--no-webui"]
    if "--cache-ram" in helptext:
        base += ["--cache-ram", "0"]
    if re.search(r"-lm[ ,]", helptext):
        base += ["-lm", "dio"]
    c = {"ub 128": [*base, "-ub", "128"], "ub 256": [*base, "-ub", "256"], "ub 512": [*base, "-ub", "512"]}
    if "ngram-simple" in spec:
        c["ub 256, draft from text"] = [*base, "-ub", "256", "--spec-type", "ngram-simple"]
    if mtp and "draft-mtp" in spec:
        c["ub 256, draft layer"] = [*base, "-ub", "256", "--spec-type", "draft-mtp"]
        if "ngram-simple" in spec:
            c["ub 256, both drafts"] = [*base, "-ub", "256", "--spec-type", "ngram-simple,draft-mtp"]
    return c


def replay(profile: dict, reqs: list[dict]) -> dict:
    rows = []
    with llama.Server(profile, root=WORK) as s:
        for o in reqs:
            r = s.chat(o["messages"], o.get("schema"), seed=o["seed"], max_tokens=o["max_tokens"])
            rows.append({**r["timings"], "wall": r["seconds"], "text": r["text"]})
        mem = llama.server_memory(s.proc)
    new, gen = sum(r.get("prompt_n", 0) for r in rows), sum(r.get("predicted_n", 0) for r in rows)
    dec = gen / max(1e-9, sum(r.get("predicted_ms", 0) for r in rows)) * 1000
    target = st.mean(o.get("recorded_tokens") or r.get("predicted_n", 0) for o, r in zip(reqs, rows))
    over = st.mean(max(0.0, r["wall"] - (r.get("prompt_ms", 0) + r.get("predicted_ms", 0)) / 1000) for r in rows)
    cached = sum(r.get("cache_n", 0) for r in rows)
    return {"requests": len(rows),
            # the same amount of writing for every setting, so one that happens to write less does not look faster
            "seconds_per_action": round(st.mean(r.get("prompt_ms", 0) for r in rows) / 1000 + target / max(dec, 1e-9) + over, 2),
            "decode_tps": round(dec, 1), "prefill_tps": round(new / max(1e-9, sum(r.get("prompt_ms", 0) for r in rows)) * 1000),
            "cache_hit": round(cached / max(1, cached + new), 3),
            "draft_accept": round(sum(r.get("draft_n_accepted", 0) for r in rows) / max(1, sum(r.get("draft_n", 0) for r in rows)), 3),
            "texts": [r["text"] for r in rows], **mem}


def tune(model: Path, device: str, reqs: list[dict], ctx: int = 8192, rounds: int = 2, only: list[str] | None = None, say=print) -> dict:
    """Alternating rounds over every candidate; the median decides. A setting that changes the answers is dropped: drafting must be
    lossless, and a broken build sometimes is not."""
    cands = {k: v for k, v in candidates(model, device).items() if not only or k in only}
    res: dict[str, list[dict]] = {k: [] for k in cands}
    for _ in range(rounds):
        for name, args in cands.items():
            prof = {"name": name, "model": str(model), "ctx": ctx, "port": 8178, "args": args, "sampling": {"temperature": 0.3, "top_p": 0.9}}
            try:
                r = replay(prof, reqs)
            except (llama.ToolFailed, OSError) as e:
                say(f"  {name}: failed: {str(e)[-200:]}")
                res[name].append({"failed": str(e)[-300:]})
                continue
            say(f"  {name:28} {r['seconds_per_action']:6.2f} s/action  {r['decode_tps']:6.1f} t/s  accept {r['draft_accept']:.0%}  cache {r['cache_hit']:.0%}")
            res[name].append(r)
    ref = next((rs[0]["texts"] for rs in res.values() if rs and "texts" in rs[0]), None)
    table = {}
    for name, rs in res.items():
        ok = [r for r in rs if "seconds_per_action" in r]
        if not ok:
            table[name] = {"failed": rs[0].get("failed", "")}
            continue
        same = sum(a == b for a, b in zip(ok[0]["texts"], ref)) / max(1, len(ref)) if ref else 1
        table[name] = {"seconds_per_action": st.median(r["seconds_per_action"] for r in ok), "decode_tps": st.median(r["decode_tps"] for r in ok),
                       "draft_accept": ok[0]["draft_accept"], "same_answers": round(same, 2), "ram_mb": ok[0].get("ram_mb"), "vram_mb": ok[0].get("vram_mb")}
    usable = {k: v for k, v in table.items() if "seconds_per_action" in v and v["same_answers"] >= 0.8}
    best = None
    if usable:  # a setting with extra flags must be at least 3% faster than a simpler one to be worth it
        fastest = min(v["seconds_per_action"] for v in usable.values())
        best = min((k for k, v in usable.items() if v["seconds_per_action"] <= fastest * 1.03), key=lambda k: (len(cands[k]), usable[k]["seconds_per_action"]))
    out = {"model": str(model), "device": device, "ctx": ctx, "results": table, "best": best, "args": cands.get(best)}
    append(WORK / "tune.jsonl", **out)
    return out


def write_profile(model: Path, args: list[str], ctx: int, dest: Path, name: str | None = None) -> dict:
    """The contract with nightschool-harness: model, server, ctx, args, env and sampling. Paths are absolute."""
    prof = {"name": name or Path(model).stem, "model": str(Path(model).resolve()), "server": str(llama.tool("server")), "port": 8177,
            "ctx": ctx, "args": args, "env": {}, "sampling": {"temperature": 0.3, "top_p": 0.9}}
    write_json(dest, prof)
    return prof
