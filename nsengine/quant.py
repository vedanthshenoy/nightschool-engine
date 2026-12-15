"""Quantize one model for this laptop: which layers can lose bits, which cannot, and whether your own data makes a better model.

Everything made from one source model lives in work/models/<model>/:
  ref.gguf           8-bit copy of the source: the reference every other version is compared with
  holdout.kld        the reference's answers on your held-out text
  imatrix-*.gguf     importance matrices: from your data, from generic data
  results.jsonl      every measurement, one line each
Quality is the KL divergence from the reference on your held-out text: how far the smaller model's next-token predictions drift.
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from . import gguf, llama, stats
from .paths import append, model_dir, read_json, rows, slug, write_json

# bytes per weight of the types the planner moves groups between
TYPE_BPW = {"q2_K": 84 / 256, "q3_K": 110 / 256, "q4_K": 144 / 256, "q5_K": 176 / 256, "q6_K": 210 / 256, "q8_0": 34 / 32,
            "iq4_xs": 136 / 256, "iq3_xxs": 98 / 256, "q4_0": 18 / 32}


class Lab:
    def __init__(self, source: Path, device: str = "auto", threads: int | None = None, kld_budget_gb: float = 3.0):
        self.source = Path(source).resolve()
        self.dir = model_dir(self.source)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = read_json(self.dir / "lab.json") or {}
        self.meta.setdefault("source", str(self.source))
        self.device = device
        self.threads = threads
        self.kld_budget = kld_budget_gb * 1e9
        self.save()

    def save(self):
        write_json(self.dir / "lab.json", self.meta)

    # ---- paths

    @property
    def ref(self) -> Path:
        return self.dir / "ref.gguf"

    @property
    def base_kld(self) -> Path:
        return self.dir / "holdout.kld"

    @property
    def results(self) -> Path:
        return self.dir / "results.jsonl"

    def model_path(self, name: str) -> Path:
        """Measurement names are free text ("sense Q4_K_S attn_q/k/v/output q3_K"); file names must not be."""
        return self.dir / f"{slug(name)}.gguf"

    def log(self, name: str) -> Path:
        return self.dir / "logs" / f"{re.sub(r'[^A-Za-z0-9._+-]+', '-', name)}.log"

    # ---- device

    def gpu_args(self, model: Path) -> list[str]:
        """Device flags for a tool run on `model`: the whole model on the GPU when it fits, as many layers as fit otherwise, or the CPU
        when there is no usable GPU or `device` is "cpu"."""
        t = ["-t", str(self.threads)] if self.threads else []
        if self.device == "cpu":
            return ["-dev", "none", "-ngl", "0", *t]
        devs = [d for d in llama.devices() if not d["integrated"]]
        if self.device not in ("auto", "cpu"):
            devs = [d for d in devs if d["id"] == self.device] or devs
        if not devs:
            return ["-dev", "none", "-ngl", "0", *t]
        d = max(devs, key=lambda d: d["free_mb"])
        h = gguf.read(model)
        size = model.stat().st_size
        room = d["free_mb"] * 1e6 * 0.9 - 700e6  # scratch memory for 512-token batches and the cache
        ngl = 99 if size <= room else max(0, int(h.blocks * room / size))
        return ["-dev", d["id"], "-ngl", str(ngl), "-fa", "off", *t]

    # ---- building blocks

    def make_ref(self) -> Path:
        if not self.ref.exists():
            h = gguf.read(self.source, tensors=False)
            if h.meta.get("general.file_type") == 7:  # already Q8_0: use it as it is
                shutil.copy2(self.source, self.ref)
            else:
                llama.run([llama.tool("quantize"), self.source, self.ref, "Q8_0", str(os.cpu_count() or 4)], self.log("make-ref"))
        return self.ref

    def imatrix(self, text: Path, out: Path, chunks: int | None = None) -> Path:
        if not out.exists():
            self.make_ref()
            with llama.GpuLock():
                llama.run([llama.tool("imatrix"), "-m", self.ref, *self.gpu_args(self.ref), "-c", "512", "-b", "512", "-f", text, "-o", out,
                           "--parse-special", "--no-ppl", "-ofreq", "1000", *(["--chunks", str(chunks)] if chunks else [])], self.log(out.stem))
        return out

    def chunks_for_budget(self) -> int:
        """The reference's answers take 2 bytes per vocabulary entry for every scored token (256 per 512-token chunk). A 250k vocabulary
        fills 3 GB in 24 chunks, so the number of chunks follows the vocabulary."""
        h = gguf.read(self.ref, tensors=False)
        vocab = h.meta.get("tokenizer.ggml.tokens")
        vocab = vocab if isinstance(vocab, int) else len(vocab or []) or 150_000
        return max(8, min(64, int(self.kld_budget / (256 * vocab * 2))))

    def make_base(self, holdout: Path) -> Path:
        if not self.base_kld.exists():
            self.make_ref()
            n = self.chunks_for_budget()
            with llama.GpuLock():
                llama.run([llama.tool("perplexity"), "-m", self.ref, *self.gpu_args(self.ref), "-c", "512", "-b", "512", "--chunks", str(n),
                           "-f", holdout, "--kl-divergence-base", self.base_kld], self.log("base"))
            self.meta["chunks"] = n
            self.save()
        return self.base_kld

    def make(self, name: str, recipe: list[str], imatrix: Path | None) -> Path:
        """recipe: a base type such as Q4_K_S, then pattern=type rules, or size=2.4G for llama-quantize's own allocation."""
        out = self.model_path(name)
        size = [r for r in recipe if r.startswith("size=")]
        rules = [r for r in recipe if "=" in r and not r.startswith("size=")]
        kind = next((r for r in recipe if "=" not in r), "Q4_K_M")
        cmd = [llama.tool("quantize")] + (["--imatrix", imatrix] if imatrix else [])
        for r in rules:
            cmd += ["--tensor-type", r]
        if size:
            cmd += ["--target-size", size[0][5:]]
        llama.run(cmd + [self.source, out, kind, str(os.cpu_count() or 4)], self.log(f"make-{name}"))
        return out

    def kl(self, model: Path, name: str, **extra) -> dict:
        with llama.GpuLock():
            out = llama.run([llama.tool("perplexity"), "-m", model, *self.gpu_args(model), "-c", "512", "-b", "512",
                             "--kl-divergence", "--kl-divergence-base", self.base_kld], self.log(f"kl-{name}"))
        r = {"name": name, "gb": round(model.stat().st_size / 1e9, 4), **stats.read_kl(out), **extra}
        return append(self.results, **r)

    def measured(self, name: str, **match) -> dict | None:
        for r in reversed(rows(self.results)):
            if r.get("name") == name and all(r.get(k) == v for k, v in match.items()):
                return r
        return None

    def build_and_measure(self, name: str, recipe: list[str], imatrix: Path | None, keep: bool = True, **extra) -> dict:
        tag = {"recipe": recipe, "imatrix": imatrix.name if imatrix else None}
        if r := self.measured(name, **tag):
            return r
        p = self.make(name, recipe, imatrix)
        try:
            r = self.kl(p, name, **tag, **extra)
        finally:
            if not keep:
                p.unlink(missing_ok=True)
        return r

    # ---- questions

    def datacheck(self, mine: Path, generic: Path | None, recipe: list[str]) -> dict:
        """Same recipe three times: no importance matrix, a generic one, one from your data. Paired over the holdout's chunks."""
        tag = "-".join(recipe)[:40]
        none = self.build_and_measure(f"check {tag} none", recipe, None, keep=False, check="none")
        yours = self.build_and_measure(f"check {tag} yours", recipe, mine, keep=False, check="yours")
        out = {"recipe": recipe, "none": _short(none), "yours": _short(yours), "yours_vs_none": stats.paired(none["chunks"], yours["chunks"])}
        if generic:
            gen = self.build_and_measure(f"check {tag} generic", recipe, generic, keep=False, check="generic")
            out["generic"] = _short(gen)
            out["yours_vs_generic"] = stats.paired(gen["chunks"], yours["chunks"])
        out["verdict"] = stats.verdict(out.get("yours_vs_generic") or out["yours_vs_none"])
        append(self.dir / "datacheck.jsonl", **out)
        return out

    def sense(self, im: Path | None, base: str = "Q4_K_S", types: tuple[str, ...] = ("q3_K", "q4_K", "q5_K", "q6_K"),
              only: list[str] | None = None, say=print) -> list[dict]:
        """Each group alone moves to every other type in `types`. The KL change per MB is how much that group matters; the in-between
        steps matter as much as the extremes (taking 6-bit embeddings to 4 bits can be free when 3 bits is not). A type a group already
        has is skipped."""
        z = self.build_and_measure(f"sense {base}", [base], im, keep=True, group="none")
        h = gguf.read(self.model_path(f"sense {base}"))
        gs = gguf.groups(h)
        self.meta["groups"] = gs
        self.meta["sense_base"] = base
        self.save()
        out = []
        for g, info in gs.items():
            if only and g not in only:
                continue
            have = {t.type_name.lower() for t in h.tensors if re.search(info["pattern"], t.name)}
            info["types"] = sorted(have)
            for t in types:
                if have == {t.lower()}:
                    continue
                r = self.build_and_measure(f"sense {base} {g} {t}", [base, f"{info['pattern']}={t}"], im, keep=False, group=g, to=t)
                d_mb = (r["gb"] - z["gb"]) * 1000
                if abs(d_mb) < 0.5:
                    continue
                row = {"group": g, "to": t, "direction": "down" if d_mb < 0 else "up", "mb": round(d_mb, 1), "kl": r["kl_mean"],
                       "d_kl": round(r["kl_mean"] - z["kl_mean"], 5), "kl_per_100mb": round((r["kl_mean"] - z["kl_mean"]) / abs(d_mb) * 100, 5)}
                say(f"  {g:28} {t:5} {row['mb']:+8.1f} MB  KL {row['d_kl']:+.4f}")
                out.append(row)
        write_json(self.dir / "sense.json", {"base": base, "base_kl": z["kl_mean"], "base_gb": z["gb"], "imatrix": im.name if im else None,
                                             "groups": gs, "rows": out})
        return out

    def plan(self, target_gb: float, sens: dict | None = None) -> dict:
        """The cheapest mix in KL that fits target_gb, assuming each group's change adds up. Multiple-choice knapsack over MB."""
        s = sens or read_json(self.dir / "sense.json")
        if not s:
            raise SystemExit("Run `nsengine sense` first.")
        return plan(s, target_gb)


def plan(s: dict, target_gb: float) -> dict:
    opts: dict[str, list[tuple[str | None, int, float]]] = {}
    for g in s["groups"]:
        opts[g] = [(None, 0, 0.0)]
    for r in s["rows"]:
        if r["group"] in opts:
            opts[r["group"]].append((r["to"], round(r["mb"]), r["d_kl"]))
    budget = round(target_gb * 1000 - s["base_gb"] * 1000)
    groups = list(opts)
    lo = sum(min(o[1] for o in opts[g]) for g in groups)
    # best[size] = (kl, choices) with size the total MB change, shifted to be non-negative
    best = {0: (0.0, ())}
    for g in groups:
        nxt: dict[int, tuple[float, tuple]] = {}
        for size, (kl, ch) in best.items():
            for t, mb, dk in opts[g]:
                k = size + mb
                v = (kl + dk, ch + ((g, t),))
                if k not in nxt or v[0] < nxt[k][0]:
                    nxt[k] = v
        best = nxt
    ok = {k: v for k, v in best.items() if k <= budget}
    if not ok:
        return {"fits": False, "smallest_gb": round(s["base_gb"] + lo / 1000, 3)}
    size, (kl, ch) = min(ok.items(), key=lambda x: (x[1][0], x[0]))
    rules = [f"{s['groups'][g]['pattern']}={t}" for g, t in ch if t]
    return {"fits": True, "recipe": [s["base"], *rules], "changes": {g: t for g, t in ch if t}, "predicted_gb": round(s["base_gb"] + size / 1000, 3),
            "predicted_kl": round(s["base_kl"] + kl, 5)}


def frontier(s: dict, sizes: list[float]) -> list[dict]:
    return [{"target_gb": t, **plan(s, t)} for t in sizes]


def _short(r: dict) -> dict:
    return {k: r[k] for k in ("gb", "kl_mean", "kl_99", "same_top") if k in r}
