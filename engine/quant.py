"""Make a smaller model for this laptop, with the rounding errors kept away from what your own work needs.

  uv run python engine/quant.py q8                     8-bit copy of the original, the reference for everything else
  uv run python engine/quant.py imatrix                importance matrix from data/calib/calib.txt
  uv run python engine/quant.py base                   reference answers on data/calib/holdout.txt
  uv run python engine/quant.py sense                  which layers suffer most when they get fewer bits
  uv run python engine/quant.py make <name> <recipe>   recipe: default type, then pattern=type ..., optionally size=2.2G for automatic
  uv run python engine/quant.py kl <file> [name]       distance from the reference, on text not used for calibration
Every measurement is added to engine/quant.jsonl.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from nightschool.paths import DATA, ENGINE
from nightschool.server import GpuLock

BIN, M, C = ENGINE / "bin", ENGINE / "models", DATA / "calib"
BF16, Q8, IM, BASE = M / "Qwen3.5-4B-BF16.gguf", M / "ref-Q8_0.gguf", C / "imatrix.gguf", C / "holdout.kld"
GPU = ["-dev", "Vulkan1", "-fa", "off"]

# One group at a time goes from 4 to 3 bits. Names are patterns on tensor names.
GROUPS = {
    "token_embd": "token_embd",
    "linear attention in": r"attn_qkv",
    "linear attention out": r"ssm_out",
    "gates": r"attn_gate",
    "full attention": r"attn_(q|k|v|output)\.",
    "ffn_down": "ffn_down",
    "ffn_up+gate early": r"blk\.([0-9]|10)\.ffn_(up|gate)",
    "ffn_up+gate middle": r"blk\.(1[1-9]|2[01])\.ffn_(up|gate)",
    "ffn_up+gate late": r"blk\.(2[2-9]|3[0-2])\.ffn_(up|gate)",
}


def sh(cmd: list, log: str) -> str:
    t = time.time()
    p = subprocess.run([str(x) for x in cmd], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    out = (p.stdout + p.stderr).decode("utf8", "replace")
    (C / f"{log}.log").write_text(out, "utf8")
    if p.returncode:
        raise SystemExit(f"{Path(cmd[0]).name} failed ({p.returncode}):\n{out[-1500:]}")
    print(f"  {log}: {time.time() - t:.0f} s", flush=True)
    return out


def note(**kw) -> None:
    with open(ENGINE / "quant.jsonl", "a", encoding="utf8") as f:
        f.write(json.dumps({"when": time.strftime("%Y-%m-%d %H:%M"), **kw}) + "\n")
    print(json.dumps(kw), flush=True)


def make(name: str, recipe: list[str], imatrix: Path | None = IM) -> Path:
    out, size = M / f"{name}.gguf", [r for r in recipe if r.startswith("size=")]
    rules = [r for r in recipe if "=" in r and not r.startswith("size=")]
    kind = next((r for r in recipe if "=" not in r), "Q4_K_M")
    cmd = [BIN / "llama-quantize.exe"] + (["--imatrix", imatrix] if imatrix else [])
    for r in rules:
        cmd += ["--tensor-type", r]
    if size:
        cmd += ["--target-size", size[0][5:]]
    sh(cmd + [BF16, out, kind, "6"], f"make-{name}")
    return out


def read_kl(out: str) -> dict:
    get = lambda k: float(re.search(k + r"\s+KLD:\s*(-?[\d.]+)", out).group(1))
    return {"kl_mean": get("Mean"), "kl_median": get("Median"), "kl_95": get(r"95\.0%"), "kl_99": get(r"99\.0%"),
            "same_top": float(re.findall(r"([\d.]+) ±\s+[\d.]+ %\s*$", out.split("=====")[0], re.M)[-1])}


def kl(model: Path, name: str, ngl: int = 99, **extra) -> dict:
    with GpuLock():
        out = sh([BIN / "llama-perplexity.exe", "-m", model, *GPU, "-ngl", ngl, "-c", "2048", "-b", "2048", "-ub", "192",
                  "--kl-divergence", "--kl-divergence-base", BASE], f"kl-{name}")
    r = {"name": name, "gb": round(model.stat().st_size / 1e9, 3), **read_kl(out), **extra}
    note(**r)
    return r


def main(a: list[str]) -> None:
    C.mkdir(parents=True, exist_ok=True)
    if a[0] == "q8":
        sh([BIN / "llama-quantize.exe", BF16, Q8, "Q8_0", "6"], "make-q8")
    elif a[0] == "imatrix":
        with GpuLock():
            sh([BIN / "llama-imatrix.exe", "-m", Q8, *GPU, "-ngl", a[1] if len(a) > 1 else "18", "-c", "2048", "-b", "2048", "-ub", "512",
                "-f", C / "calib.txt", "-o", IM, "--parse-special", "--no-ppl", "--process-output", "-ofreq", "20"], "imatrix")
    elif a[0] == "base":
        with GpuLock():
            sh([BIN / "llama-perplexity.exe", "-m", Q8, *GPU, "-ngl", a[1] if len(a) > 1 else "18", "-c", "2048", "-b", "2048", "-ub", "512",
                "-f", C / "holdout.txt", "--save-all-logits", BASE], "base")
    elif a[0] == "sense":
        ref = make("sense", ["Q4_K_S"])
        z = kl(ref, "all 4 bits", group="none")
        for g, pat in GROUPS.items():
            if len(a) > 1 and g not in a[1:]:
                continue
            p = make("sense", ["Q4_K_S", f"{pat}=q3_K"])
            r = kl(p, f"3 bits: {g}", group=g)
            saved = (z["gb"] - r["gb"]) * 1000
            note(group=g, mb_saved=round(saved), kl_per_100mb=round((r["kl_mean"] - z["kl_mean"]) / max(saved, 1) * 100, 5))
    elif a[0] == "make":
        kl(make(a[1], a[2:]), a[1], recipe=a[2:])
    elif a[0] == "kl":
        kl(Path(a[1]), a[2] if len(a) > 2 else Path(a[1]).stem)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:] or [""])
