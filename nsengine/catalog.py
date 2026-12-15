"""Which model, at which quantization, fits this laptop and how fast it should run.

Sizes and architecture come from Hugging Face directly: the file list gives every quantization's size, and the first megabytes of
one GGUF give the layer layout, so the memory for the attention cache is computed rather than guessed. Speed is estimated from
memory bandwidth: writing one token reads every active weight once. `nsengine bench` replaces the estimate with a measurement.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request

from . import gguf
from .paths import WORK, read_json, write_json

# Instruct models that are worth running on a laptop. Add your own with --repo. Sizes are read live, so the list only names them.
REPOS = [
    "unsloth/Qwen3.5-0.8B-GGUF", "unsloth/Qwen3.5-2B-GGUF", "unsloth/Qwen3.5-4B-GGUF", "unsloth/Qwen3.5-9B-GGUF",
    "unsloth/Qwen3.6-35B-A3B-GGUF", "unsloth/Qwen4-35B-A3B-GGUF",
    "unsloth/gemma-4-E2B-it-GGUF", "unsloth/gemma-4-E4B-it-GGUF", "unsloth/gemma-4-12b-it-GGUF", "unsloth/gemma-4-26B-A4B-it-GGUF",
    "unsloth/Ministral-3-3B-Instruct-2512-GGUF", "unsloth/Ministral-3-8B-Instruct-2512-GGUF",
    "LiquidAI/LFM2.5-1.2B-Instruct-GGUF", "unsloth/SmolLM3-3B-GGUF", "ibm-granite/granite-4.2-3b-GGUF", "ibm-granite/granite-4.2-8b-GGUF",
]
HF = "https://huggingface.co"
QUANT = re.compile(r"[-_.]((?:UD-)?(?:I?Q\d_[A-Z0-9_]+?|Q\d_\d|BF16|F16|F32|MXFP4(?:_MOE)?))(?:-\d{5}-of-\d{5})?\.gguf$", re.I)
SKIP = re.compile(r"mmproj|imatrix|draft|dflash|(^|/)mtp[-/]", re.I)  # draft heads for speculative decoding are not models of their own


def _get(url: str):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nsengine"}), timeout=60))


def files(repo: str) -> dict[str, dict]:
    """quant -> {"files": [...], "bytes": total} for one repo. Split files are added up."""
    tree = _get(f"{HF}/api/models/{repo}/tree/main?recursive=true")
    out: dict[str, dict] = {}
    for f in tree:
        if f.get("type") != "file" or not f["path"].endswith(".gguf") or SKIP.search(f["path"]):
            continue
        m = QUANT.search(f["path"])
        if not m:
            continue
        q = m.group(1).upper().replace("UD-", "UD-")
        e = out.setdefault(q, {"files": [], "sizes": [], "bytes": 0})
        size = f.get("size") or (f.get("lfs") or {}).get("size", 0)
        e["files"].append(f["path"])
        e["sizes"].append(size)
        e["bytes"] += size
    extra = [f["path"] for f in tree if f.get("type") == "file" and "imatrix" in f["path"].lower()]
    if extra:
        out["_imatrix"] = {"files": extra, "bytes": 0}
    return out


def arch(repo: str, fs: dict) -> dict:
    """Layer layout from the smallest quantization of the repo. A model split into several files has part of its tensors in each
    file's header, so every part is read."""
    q, e = min(((q, e) for q, e in fs.items() if not q.startswith("_")), key=lambda x: (len(x[1]["files"]), x[1]["bytes"]))
    h = None
    for f, size in zip(e["files"], e["sizes"]):
        part = gguf.read(f"{HF}/{repo}/resolve/main/{urllib.parse.quote(f)}", size=size)
        if h is None:
            h = part
        else:
            h.tensors += part.tensors
    exp = sum(t.nbytes for t in h.tensors if "_exps" in t.name)
    total = h.weights_bytes() or 1
    n_vocab = h.meta.get("tokenizer.ggml.tokens")
    tied = not any(t.role == "output" for t in h.tensors)
    lookup = [t for t in h.tensors if t.role == "per_layer_token_embd" or (t.role == "token_embd" and not tied)]
    return {"arch": h.arch, "blocks": h.blocks, "params": h.params(), "kv_per_token": h.kv_bytes_per_token(),
            "n_embd": int(h.get("embedding_length", 0)), "n_vocab": n_vocab if isinstance(n_vocab, int) else len(n_vocab or []),
            "experts": h.get("expert_count"), "experts_used": h.get("expert_used_count"), "expert_share": exp / total,
            # embedding tables are looked up, one row per token: they take memory but are not read in full for every token
            "lookup_share": sum(t.nbytes for t in lookup) / total, "lookup_params": sum(_n(t) for t in lookup),
            "ctx_trained": h.get("context_length"), "measured_on": q}


def load(repos: list[str], refresh: bool = False, say=print) -> list[dict]:
    """One row per repo: its quantizations and layer layout. Cached for a week in work/catalog.json."""
    cache = read_json(WORK / "catalog.json") or {}
    out = []
    for r in repos:
        c = cache.get(r)
        if refresh or not c or time.time() - c["at"] > 7 * 86400:
            try:
                say(f"  reading {r}")
                fs = files(r)
                c = {"at": time.time(), "repo": r, "quants": fs, **arch(r, fs)}
            except Exception as e:  # a renamed or private repo must not stop the others
                say(f"  skipped {r}: {type(e).__name__}: {str(e)[:120]}")
                continue
            cache[r] = c
            write_json(WORK / "catalog.json", cache)
        out.append(c)
    return out


def _n(t) -> int:
    n = 1
    for d in t.shape:
        n *= d
    return n


# ---- fitting

def compute_buffer(n_vocab: int, n_embd: int, ubatch: int = 256) -> float:
    """Scratch memory while reading a prompt: the logits of one micro-batch dominate with large vocabularies. Calibrated on an
    RX 5500M: Qwen3.5-4B needs 456 MB at -ub 512."""
    return n_vocab * ubatch * 4 * 0.85 + n_embd * ubatch * 4 * 12


def quality(params: float, bpw: float, experts: int | None, used: int | None, expert_share: float) -> float:
    """A rough guide, not a benchmark: effective size times how much survives quantization. Mixture-of-experts models count as the
    geometric mean of their total and active size. Below about 3.5 bits per weight quality falls quickly."""
    p = params
    if experts and used:
        active = params * (1 - expert_share) + params * expert_share * used / experts
        p = math.sqrt(params * active)
    keep = 1 / (1 + math.exp(-(bpw - 3.2) * 2.2))
    return p / 1e9 * keep


def unpack_factor(q: str, backend: str) -> float:
    """3-bit, 2-bit and i-quant formats take longer to unpack than 4-bit K-quants. Measured on an RX 5500M with Vulkan: Q3_K_M wrote
    35 tokens/s against 42 for a larger Q4_K_S. CUDA and Metal have kernels tuned for them, so no penalty is assumed there."""
    if backend in ("CUDA", "MTL", "Metal"):
        return 1.0
    return 0.8 if re.search(r"(^|-)(I?Q[123]_|IQ4)", q) else 1.0


def quality_bits(q: str, bpw: float) -> float:
    """Legacy formats (Q4_0, Q5_1 ...) keep less per bit than K-quants; i-quants keep a little more. Measured on Qwen3.5-4B:
    Q4_0 at 2.62 GB had twice the KL of Q4_K_S at 2.63 GB."""
    if re.search(r"(^|-)Q\d_\d$", q):
        return bpw - 0.6
    if re.search(r"(^|-)IQ", q):
        return bpw + 0.2
    return bpw


def fit(m: dict, q: str, size: int, hw: dict, ctx: int, ram_budget_mb: float, eff: float = 0.5) -> dict | None:
    """Where the model goes and how fast it should write. None if it does not fit at all.

    Memory: weights, the attention cache for `ctx` tokens, scratch memory, and about 100 MB of driver overhead. Embedding tables stay in
    RAM, as llama.cpp keeps them. Speed: bytes read per token divided by bandwidth; spec-sheet bandwidth is multiplied by `eff`
    (about half is reached in practice), measured bandwidth is used as is. A model too large for the GPU is split: for a mixture of
    experts the experts go to the CPU first, since only the few in use are read for each token."""
    params = m["params"] or 1
    look = m.get("lookup_share", 0)
    ex = m.get("expert_share", 0) if m.get("experts") else 0
    used = (m.get("experts_used") or 1) / (m.get("experts") or 1) if ex else 1
    kv = m["kv_per_token"] * ctx
    comp, over = compute_buffer(m["n_vocab"], m["n_embd"]), 100e6
    dense, experts, tables = size * (1 - ex - look), size * ex, size * look
    read = lambda d, e: d + e * used + kv * 0.5  # bytes read per token; on average half the cache is filled
    ram = ram_budget_mb * 1e6
    cpu_bw = (hw.get("cpu_effective_gbps") or (hw["memory"].get("bandwidth_gbps") or 40) * eff) * 1e9
    best = None
    for g in (g for g in hw["gpus"] if not g["integrated"]):
        vram = g["free_mb"] * 1e6 * 0.97
        gbw = (g["bandwidth_gbps"] or 200) * (1 if g["bandwidth_from"] == "measured" else eff) * 1e9 * unpack_factor(q, g["backend"])
        room = vram - comp - over
        if dense + experts + kv <= room:
            gpu_b, cpu_b, cpu_mem, share = read(dense, experts), 0.0, 0.0, 1.0
        elif ex and dense + kv <= room:
            on = (room - dense - kv) / experts
            gpu_b, cpu_b, cpu_mem = read(dense, experts * on), experts * (1 - on) * used, experts * (1 - on)
            share = gpu_b / (gpu_b + cpu_b)
        else:
            share = room / (dense + experts + kv)
            if share < 0.25:
                continue
            gpu_b, cpu_b = read(dense, experts) * share, read(dense, experts) * (1 - share)
            cpu_mem = (dense + experts + kv) * (1 - share)
        need_ram = cpu_mem + tables + 0.6e9
        if need_ram > ram:
            continue
        plan = {"where": g["id"] if share == 1 else f"{g['id']} + CPU", "gpu_share": round(share, 2), "ram_gb": need_ram / 1e9,
                "vram_gb": min(vram, dense + experts + kv + comp + over) / 1e9, "tps": 1 / (gpu_b / gbw + (cpu_b / cpu_bw if cpu_b else 0))}
        if not best or plan["tps"] > best["tps"]:
            best = plan
    if not best:  # the CPU, or a GPU that shares RAM: everything lives in RAM
        need = size + kv + comp + 0.6e9
        if need > ram:
            return None
        igpu = next((g for g in hw["gpus"] if g["integrated"]), None)
        best = {"where": igpu["id"] if igpu else "CPU", "gpu_share": 0.0, "vram_gb": 0, "ram_gb": need / 1e9, "tps": cpu_bw / read(dense, experts)}
    return {**best, "bpw": round(size * 8 / params, 2), "gb": round(size / 1e9, 2), "kv_gb": round(kv / 1e9, 2), "tps": round(best["tps"], 1),
            "quality": round(quality(params - m.get("lookup_params", 0), quality_bits(q, size * 8 / params), m.get("experts"), m.get("experts_used"),
                                     ex / max(1e-9, 1 - look)), 2)}


def rank(models: list[dict], hw: dict, ctx: int, ram_budget_mb: float, min_tps: float) -> list[dict]:
    rows = []
    for m in models:
        for q, e in m["quants"].items():
            if q.startswith("_") or q in ("F32",) or not e["bytes"]:
                continue
            f = fit(m, q, e["bytes"], hw, ctx, ram_budget_mb)
            if f:
                rows.append({"repo": m["repo"], "quant": q, "files": e["files"], "params_b": round(m["params"] / 1e9, 1),
                             "moe": bool(m.get("experts")), **f, "fast_enough": f["tps"] >= min_tps})
    # fast enough first, then the most capable, then the fastest
    return sorted(rows, key=lambda r: (not r["fast_enough"], -r["quality"], -r["tps"]))


def best_per_model(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        if r["repo"] not in seen:
            seen.add(r["repo"])
            out.append(r)
    return out


def ram_budget(hw: dict) -> float:
    """What a model may use with the usual apps open: total RAM minus a reserve for Windows and a browser."""
    total = hw["memory"]["total_mb"]
    return total - max(2500, total * 0.25)
