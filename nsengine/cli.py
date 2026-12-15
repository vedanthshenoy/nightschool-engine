"""nsengine: find the best local model for this laptop, and quantize it layer by layer for your own work."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.parse
from pathlib import Path

from . import bench, calib, catalog, gguf, hw, llama, quant, report, stats
from .paths import WORK, read_json, write_json

GENERIC_TEXT = "https://gist.githubusercontent.com/bartowski1182/eb213dccb3571f863da82e99418f81e8/raw/calibration_datav3.txt"


def pick_device(want: str) -> str:
    if want != "auto":
        return want
    devs = [d for d in llama.devices() if not d["integrated"]]
    return max(devs, key=lambda d: d["free_mb"])["id"] if devs else "cpu"


# ---- commands

def cmd_setup(a) -> int:
    vendors = {"nvidia"} if a.nvidia or shutil.which("nvidia-smi") else set()
    llama.setup(Path(a.dest) if a.dest else None, vendors)
    return 0


def cmd_scan(a) -> int:
    s = hw.scan()
    write_json(WORK / "scan.json", s)
    print(json.dumps(s, indent=1) if a.json else hw.summary(s))
    return 0


def cmd_pick(a) -> int:
    s = hw.scan()
    budget = a.ram_gb * 1024 if a.ram_gb else catalog.ram_budget(s)
    if a.vram_gb:
        for g in s["gpus"]:
            g["free_mb"] = a.vram_gb * 1024
    models = catalog.load(list(dict.fromkeys(catalog.REPOS + (a.repo or []))) if not a.only else a.repo, refresh=a.refresh)
    rows = catalog.rank(models, s, a.ctx, budget, a.min_tps)
    best = catalog.best_per_model(rows) if not a.all else rows
    print(hw.summary(s))
    print(f"\nModel memory budget: {budget / 1024:.1f} GB of RAM besides the GPU, {a.ctx} tokens of context, at least {a.min_tps:g} tokens/s.\n")
    print(f"{'model':44} {'quant':12} {'GB':>5} {'bits':>5} {'where':16} {'tok/s':>6} {'quality':>8}")
    for r in best[:a.top]:
        mark = "" if r["fast_enough"] else "  (slow)"
        print(f"{r['repo'].split('/')[-1].removesuffix('-GGUF')[:44]:44} {r['quant']:12} {r['gb']:5.2f} {r['bpw']:5.2f} {r['where']:16} {r['tps']:6.1f} {r['quality']:8.2f}{mark}")
    rec = recommend(rows)
    if rec:
        print(f"\nStart with {rec['repo']} {rec['quant']}: about {rec['tps']:.0f} tokens/s on {rec['where']}.")
        print(f"  nsengine get {rec['repo']} --quant {rec['quant']}" + ("" if a.no_source else "   (add --source to fetch the original for your own quantization)"))
    print("\nSpeeds are estimates from memory bandwidth until `nsengine bench` measures this machine; quality is a rough size-and-bits guide.\n"
          "Across model families only a test on your own task decides (nightschool-harness does that).")
    write_json(WORK / "pick.json", {"scan": s, "ctx": a.ctx, "min_tps": a.min_tps, "rows": rows[:200], "recommended": rec})
    return 0


def recommend(rows: list[dict]) -> dict | None:
    """The most capable model that is fast enough; within it, a quantization at least 1.5x faster for under 5% of the quality wins."""
    fast = [r for r in rows if r["fast_enough"]]
    if not fast:
        return None
    top = fast[0]
    same = [r for r in fast if r["repo"] == top["repo"] and r["quality"] >= top["quality"] * 0.95 and r["tps"] >= top["tps"] * 1.5]
    return max(same, key=lambda r: r["tps"]) if same else top


def cmd_get(a) -> int:
    fs = catalog.files(a.repo)
    quants = [q for q in fs if not q.startswith("_")]
    want = []
    if a.quant:
        if a.quant not in fs:
            raise SystemExit(f"{a.repo} has no {a.quant}. It has: {', '.join(sorted(quants))}")
        want += fs[a.quant]["files"]
    if a.source:
        src = next((q for q in ("BF16", "F16", "F32", "Q8_0") if q in fs), None)
        if not src:
            raise SystemExit(f"{a.repo} has no 16-bit or 8-bit original to quantize from.")
        want += fs[src]["files"]
        want += fs.get("_imatrix", {}).get("files", [])
    if not want:
        raise SystemExit(f"Say what to fetch: --quant one of {', '.join(sorted(quants))}, and/or --source.")
    dest = WORK / "hf" / a.repo.replace("/", "--")
    for f in want:
        p = llama.download(f"{catalog.HF}/{a.repo}/resolve/main/{urllib.parse.quote(f)}", dest / f)
        print(p)
    meta = read_json(dest / "repo.json") or {}
    write_json(dest / "repo.json", {**meta, "repo": a.repo})
    return 0


def _lab(a) -> quant.Lab:
    lab = quant.Lab(Path(a.source), device=a.device, threads=a.threads)
    repo = read_json(Path(a.source).resolve().parent / "repo.json") or read_json(Path(a.source).resolve().parent.parent / "repo.json")
    if repo and "hf_repo" not in lab.meta:
        lab.meta["hf_repo"] = repo["repo"]
        lab.save()
    return lab


def _calib_dir(lab: quant.Lab) -> Path:
    return lab.dir / "calib"


def cmd_calib(a) -> int:
    lab = _lab(a)
    h = gguf.read(lab.source, tensors=False)
    tmpl = h.meta.get("tokenizer.chat_template")
    kind = calib.template_kind(tmpl)
    claude = None if a.no_claude else Path(a.claude or Path.home() / ".claude" / "projects")
    info = calib.build(_calib_dir(lab), claude=claude if claude and claude.exists() else None, nightschool=Path(a.nightschool) if a.nightschool else None,
                       folder=Path(a.folder) if a.folder else None, kind=kind, think="<think>" in (tmpl or ""), tokens=a.tokens)
    print(json.dumps(info, indent=1))
    print(f"Written to {_calib_dir(lab)}. Look through holdout.txt and calib.txt before sharing them: they hold your own sessions.")
    return 0


def generic_imatrix(lab: quant.Lab, tokens: int) -> Path | None:
    """The ready-made importance matrix from the model's Hugging Face repo when there is one, otherwise one built from a widely used
    generic calibration text of the same length as yours."""
    out = lab.dir / "imatrix-generic.gguf"
    if out.exists():
        return out
    here = sorted(lab.source.parent.glob("imatrix*"))
    if here:
        out.write_bytes(here[0].read_bytes())
        lab.meta["generic_imatrix"] = f"ready-made: {here[0].name}"
        lab.save()
        return out
    text = llama.download(GENERIC_TEXT, WORK / "downloads" / "calibration_datav3.txt")
    lab.meta["generic_imatrix"] = "built from calibration_datav3.txt (generic text)"
    lab.save()
    return lab.imatrix(text, out, chunks=max(8, tokens // 512))


def _prepare(lab: quant.Lab) -> tuple[Path, int]:
    c = _calib_dir(lab)
    if not (c / "calib.txt").exists():
        raise SystemExit(f"Make the calibration text first: nsengine calib {lab.source}")
    tokens = (read_json(c / "calib.json") or {}).get("calib_tokens_about", 150_000)
    lab.make_ref()
    mine = lab.imatrix(c / "calib.txt", lab.dir / "imatrix-yours.gguf")
    lab.make_base(c / "holdout.txt")
    return mine, tokens


def cmd_check(a) -> int:
    lab = _lab(a)
    mine, tokens = _prepare(lab)
    gen = None if a.no_generic else generic_imatrix(lab, tokens)
    for r in a.recipe or ["Q4_K_M"]:
        out = lab.datacheck(mine, gen, r.split("+"))
        print(report.datacheck_text(out, lab.meta.get("generic_imatrix")))
    report.write(lab)
    return 0


def cmd_sense(a) -> int:
    lab = _lab(a)
    mine, tokens = _prepare(lab)
    im = {"yours": mine, "generic": None, "none": None}[a.imatrix]
    if a.imatrix == "generic":
        im = generic_imatrix(lab, tokens)
    lab.sense(im, base=a.base, types=tuple(a.types.split(",")), only=a.group)
    print(report.sense_text(read_json(lab.dir / "sense.json")))
    report.write(lab)
    return 0


def cmd_plan(a) -> int:
    lab = _lab(a)
    s = read_json(lab.dir / "sense.json")
    if not s:
        raise SystemExit(f"Run `nsengine sense {a.source}` first.")
    sizes = a.size or [round(s["base_gb"] * f, 2) for f in (0.9, 0.95, 1.0, 1.05, 1.1)]
    for t in sizes:
        p = quant.plan(s, t)
        if not p["fits"]:
            print(f"{t:.2f} GB: cannot be reached by these groups (smallest {p['smallest_gb']} GB)")
            continue
        print(f"{t:.2f} GB: predicted {p['predicted_gb']:.3f} GB, KL {p['predicted_kl']:.4f}  " + (", ".join(f"{g}->{x}" for g, x in p["changes"].items()) or "base unchanged"))
        if a.build:
            im = lab.dir / s["imatrix"] if s.get("imatrix") else None
            name = f"mix-{t:.2f}"
            r = lab.build_and_measure(name, p["recipe"], im, keep=True, plan_target=t, predicted_kl=p["predicted_kl"])
            print(f"   built {name}.gguf: {r['gb']:.3f} GB, KL {r['kl_mean']:.4f} (predicted {p['predicted_kl']:.4f}), 99% {r['kl_99']:.3f}")
            if a.compare:
                # llama-quantize counts --target-size in GiB, the plan in GB
                auto = lab.build_and_measure(f"auto-{t:.2f}", [s["base"], f"size={t * 1e9 / 2 ** 30:.4f}G"], im, keep=False, plan_target=t)
                print(f"   llama-quantize --target-size at the same size: {auto['gb']:.3f} GB, KL {auto['kl_mean']:.4f}"
                      f" -> {stats.verdict(stats.paired(auto['chunks'], r['chunks']))} for the plan")
    report.write(lab)
    return 0


def cmd_bench(a) -> int:
    dev = pick_device(a.device)
    r = bench.speed(Path(a.model), dev, threads=a.threads)
    print(f"{r['model']} on {dev}: reads prompts at {r['pp512']} tokens/s, writes {r['tg128']} tokens/s "
          f"(about {r['effective_gbps']} GB/s of weights read, saved for `pick`)")
    return 0


def cmd_tune(a) -> int:
    dev = pick_device(a.device)
    model = Path(a.model).resolve()
    if a.nightschool:
        reqs = bench.traffic_nightschool(Path(a.nightschool))
    else:
        cdirs = sorted(WORK.glob("models/*/calib/holdout.txt"), key=lambda p: p.stat().st_mtime)
        if not cdirs:
            raise SystemExit("No requests to replay: pass --nightschool <harness data dir>, or run `nsengine calib` first.")
        reqs = bench.traffic_conversations(cdirs[-1].parent)
    reqs = reqs[:a.requests]
    print(f"Replaying {len(reqs)} requests on {dev}, {a.rounds} rounds")
    r = bench.tune(model, dev, reqs, ctx=a.ctx, rounds=a.rounds, only=a.only)
    if not r["best"]:
        print("No setting worked.")
        return 1
    dest = Path(a.profile) if a.profile else WORK / "profile.json"
    bench.write_profile(model, r["args"], a.ctx, dest)
    print(f"Fastest: {r['best']} ({r['results'][r['best']]['seconds_per_action']} s per request). Profile written to {dest}")
    return 0


def cmd_report(a) -> int:
    lab = _lab(a)
    print(report.write(lab).read_text("utf8"))
    return 0


def main(argv=None) -> int:
    for f in (sys.stdout, sys.stderr):
        f.reconfigure(encoding="utf8", errors="replace")
    ap = argparse.ArgumentParser(prog="nsengine", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def lab_args(p):
        p.add_argument("source", help="the original model: a BF16/F16 GGUF, or Q8_0 if that is all you have")
        p.add_argument("--device", default="auto", help="auto, cpu, or a device id from `nsengine scan` such as Vulkan1 or CUDA0")
        p.add_argument("--threads", type=int)

    p = sub.add_parser("setup", help="download llama.cpp for this machine"); p.add_argument("--dest"); p.add_argument("--nvidia", action="store_true"); p.set_defaults(f=cmd_setup)
    p = sub.add_parser("scan", help="what this laptop has"); p.add_argument("--json", action="store_true"); p.set_defaults(f=cmd_scan)
    p = sub.add_parser("pick", help="which model and quantization fit, and how fast they should run")
    p.add_argument("--ctx", type=int, default=8192); p.add_argument("--min-tps", type=float, default=20); p.add_argument("--ram-gb", type=float)
    p.add_argument("--vram-gb", type=float, help="assume this much free GPU memory"); p.add_argument("--repo", action="append", help="also consider this Hugging Face repo")
    p.add_argument("--only", action="store_true", help="consider only the --repo ones"); p.add_argument("--all", action="store_true", help="every quantization, not the best per model")
    p.add_argument("--top", type=int, default=15); p.add_argument("--refresh", action="store_true"); p.add_argument("--no-source", action="store_true")
    p.set_defaults(f=cmd_pick)
    p = sub.add_parser("get", help="download a model from Hugging Face"); p.add_argument("repo"); p.add_argument("--quant")
    p.add_argument("--source", action="store_true", help="the 16-bit original and the ready-made importance matrix, for your own quantization"); p.set_defaults(f=cmd_get)
    p = sub.add_parser("calib", help="calibration and holdout text from your own work"); lab_args(p)
    p.add_argument("--claude", help="Claude Code transcripts (default ~/.claude/projects)"); p.add_argument("--no-claude", action="store_true")
    p.add_argument("--nightschool", help="nightschool-harness data folder with recorded student runs"); p.add_argument("--folder", help="a folder of your code or notes")
    p.add_argument("--tokens", type=int, default=150_000); p.set_defaults(f=cmd_calib)
    p = sub.add_parser("check", help="does calibrating on your data make a better model? none vs generic vs yours"); lab_args(p)
    p.add_argument("--recipe", action="append", help="quantization to test, e.g. Q4_K_M (default) or Q3_K_M; repeatable"); p.add_argument("--no-generic", action="store_true")
    p.set_defaults(f=cmd_check)
    p = sub.add_parser("sense", help="which layer groups lose most from fewer bits"); lab_args(p)
    p.add_argument("--base", default="Q4_K_S"); p.add_argument("--types", default="q3_K,q4_K,q5_K,q6_K", help="types each group is tried at")
    p.add_argument("--imatrix", choices=["yours", "generic", "none"], default="yours"); p.add_argument("--group", action="append"); p.set_defaults(f=cmd_sense)
    p = sub.add_parser("plan", help="the best bits per group for a target size"); lab_args(p)
    p.add_argument("--size", type=float, action="append", help="target GB; repeatable"); p.add_argument("--build", action="store_true", help="build and measure it")
    p.add_argument("--compare", action="store_true", help="also build llama-quantize's own --target-size mix at the same size"); p.set_defaults(f=cmd_plan)
    p = sub.add_parser("bench", help="measure speed here"); p.add_argument("model"); p.add_argument("--device", default="auto"); p.add_argument("--threads", type=int)
    p.set_defaults(f=cmd_bench)
    p = sub.add_parser("tune", help="fastest llama-server settings on replayed requests; writes profile.json"); p.add_argument("model")
    p.add_argument("--device", default="auto"); p.add_argument("--nightschool", help="replay recorded student runs from this harness data folder")
    p.add_argument("--ctx", type=int, default=8192); p.add_argument("--rounds", type=int, default=2); p.add_argument("--requests", type=int, default=30)
    p.add_argument("--only", action="append"); p.add_argument("--profile", help="where to write the profile (default work/profile.json)"); p.set_defaults(f=cmd_tune)
    p = sub.add_parser("report", help="everything measured for one model, as markdown"); lab_args(p); p.set_defaults(f=cmd_report)
    a = ap.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
