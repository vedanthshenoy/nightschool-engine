"""Plain-language results for one model: work/models/<model>/REPORT.md."""
from __future__ import annotations

from pathlib import Path

from . import stats
from .paths import WORK, read_json, rows


def _pct(p: dict) -> str:
    """'12.3% lower KL' with the interval in the same terms: positive numbers are lower KL, negative higher."""
    word = "lower" if p["pct"] >= 0 else "higher"
    return (f"{abs(p['pct']):.1f}% {word} KL (95% interval: {p['pct_low']:+.1f}% to {p['pct_high']:+.1f}%, where + is lower; "
            f"lower on {p['b_better_chunks']} of {p['n']} chunks)")


def datacheck_text(r: dict, generic_from: str | None = None) -> str:
    recipe = "+".join(r["recipe"])
    L = [f"## Does your data help? ({recipe})", "",
         "| importance matrix | GB | mean KL | 99% KL | same top token |", "|---|---|---|---|---|"]
    for k, label in (("none", "none"), ("generic", f"generic ({generic_from or 'ready-made'})"), ("yours", "your data")):
        if k in r:
            x = r[k]
            L.append(f"| {label} | {x['gb']:.3f} | {x['kl_mean']:.4f} | {x['kl_99']:.3f} | {x['same_top']:.1f}% |")
    L.append("")
    L.append(f"- Your data against none: {_pct(r['yours_vs_none'])}")
    if "yours_vs_generic" in r:
        L.append(f"- Your data against generic: {_pct(r['yours_vs_generic'])}")
    v = r["verdict"]
    what = "generic" if "yours_vs_generic" in r else "no"
    L.append("")
    L.append({"better": f"**Verdict: your data helps.** Quantize with your own importance matrix rather than {what} calibration.",
              "same": f"**Verdict: no measurable difference** from {what} calibration on this recipe. A ready-made quantization is as good for your work.",
              "worse": f"**Verdict: your data does worse** than {what} calibration here. Check that calib.txt really looks like your work, and that it is large enough.",
              "unknown": "Too few chunks to judge."}[v])
    return "\n".join(L)


def sense_text(s: dict) -> str:
    """One row per group: the KL change and the MB change for each type it was tried at, most sensitive group first."""
    by: dict[str, dict] = {}
    for r in s["rows"]:
        by.setdefault(r["group"], {})[r["to"]] = r
    types = sorted({r["to"] for r in s["rows"]})
    worst = lambda g: max((r["kl_per_100mb"] for r in by[g].values() if r["direction"] == "down"), default=0)
    order = sorted(by, key=lambda g: -worst(g))
    L = [f"## Which layers matter (from {s['base']}, {s['base_gb']:.3f} GB, KL {s['base_kl']:.4f})", "",
         "Each group alone moved to another type: KL change and MB change. The last column is the KL lost per 100 MB saved at the",
         "smallest type tried: high means keep its bits.", "",
         "| group | MB | now | " + " | ".join(types) + " | KL per 100 MB saved |", "|---|---|---|" + "---|" * len(types) + "---|"]
    for g in order:
        cells = [f"{by[g][t]['d_kl']:+.4f} ({by[g][t]['mb']:+.0f})" if t in by[g] else "" for t in types]
        info = s["groups"].get(g, {})
        L.append(f"| {g} | {info.get('mb', '')} | {'/'.join(info.get('types', []))} | " + " | ".join(cells) + f" | {worst(g):.3f} |")
    if order:
        L += ["", f"Most sensitive: **{order[0]}**. Least sensitive: **{order[-1]}**."]
    return "\n".join(L)


def write(lab) -> Path:
    L = [f"# {Path(lab.meta['source']).name}", ""]
    if lab.meta.get("hf_repo"):
        L.append(f"Source: {lab.meta['hf_repo']}")
    calib = read_json(lab.dir / "calib" / "calib.json")
    if calib:
        L.append(f"Calibration text: about {calib['calib_tokens_about']:,} tokens ({', '.join(f'{k} {v:,}' for k, v in calib['by_source'].items())}); "
                 f"held-out text: about {calib['holdout_tokens_about']:,} tokens, {lab.meta.get('chunks', '?')} chunks of 512 measured.")
    L.append("Quality is the KL divergence from an 8-bit reference on held-out text from your own work: lower is closer to the original.\n")
    seen = set()
    for r in reversed(rows(lab.dir / "datacheck.jsonl")):
        key = "+".join(r["recipe"])
        if key not in seen:
            seen.add(key)
            L += [datacheck_text(r, lab.meta.get("generic_imatrix")), ""]
    s = read_json(lab.dir / "sense.json")
    if s:
        L += [sense_text(s), ""]
    mixes = list({r["name"]: r for r in rows(lab.results) if r["name"].startswith(("mix-", "auto-"))}.values())  # the latest of each
    if mixes:
        L += ["## Mixes for a target size", "", "| model | GB | mean KL | predicted KL | 99% KL | same top token |", "|---|---|---|---|---|---|"]
        for r in mixes:
            L.append(f"| {r['name']} | {r['gb']:.3f} | {r['kl_mean']:.4f} | {r.get('predicted_kl', '')} | {r['kl_99']:.3f} | {r['same_top']:.1f}% |")
        L.append("")
        for m in (r for r in mixes if r["name"].startswith("mix-")):
            auto = next((x for x in mixes if x["name"] == "auto-" + m["name"][4:]), None)
            if auto:
                p = stats.paired(auto["chunks"], m["chunks"])
                L.append(f"- {m['name']} against llama-quantize's own mix at the same size: {_pct(p)}: {stats.verdict(p)}")
        L.append("")
    sp = [r for r in rows(WORK / "speed.jsonl") if r["model"].startswith(lab.dir.name) or (lab.dir / r["model"]).exists()]
    if sp:
        L += ["## Speed", "", "| model | device | prompt tokens/s | written tokens/s |", "|---|---|---|---|"]
        L += [f"| {r['model']} | {r['device']} | {r['pp512']} | {r['tg128']} |" for r in sp]
        L.append("")
    out = lab.dir / "REPORT.md"
    out.write_text("\n".join(L), "utf8")
    return out
