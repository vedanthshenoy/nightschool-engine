"""Read llama-perplexity's KL output, and decide whether one model is closer to the reference than another, or only seems so."""
from __future__ import annotations

import math
import re

_ROW = re.compile(r"^\s*(\d+)\s+([\d.]+)\s+±\s+[\d.]+\s+(-?[\d.]+)\s+±\s+[\d.]+\s+(-?[\d.]+)\s+±\s+[\d.]+\s+([\d.]+)\s+±\s+[\d.]+\s+%\s+([\d.]+)\s+±", re.M)


def read_kl(out: str) -> dict:
    """The summary numbers, and the KL of every chunk on its own: the table shows running means over equal-sized chunks, so
    chunk i is i*m_i - (i-1)*m_(i-1)."""
    get = lambda k: float(re.search(k + r"\s+KLD:\s*(-?[\d.]+)", out).group(1))
    rows = [(int(m.group(1)), float(m.group(4)), float(m.group(6))) for m in _ROW.finditer(out)]
    chunks, top = [], []
    prev_kl = prev_top = 0.0
    for i, kl, same in rows:
        chunks.append(round(i * kl - (i - 1) * prev_kl, 6))
        top.append(round(i * same - (i - 1) * prev_top, 4))
        prev_kl, prev_top = kl, same
    same_top = re.search(r"Same top p:\s*([\d.]+)", out)
    return {"kl_mean": get("Mean"), "kl_median": get("Median"), "kl_95": get(r"95\.0%"), "kl_99": get(r"99\.0%"),
            "same_top": float(same_top.group(1)) if same_top else (rows[-1][2] if rows else None), "chunks": chunks}


def paired(a: list[float], b: list[float]) -> dict:
    """How much lower b's KL is than a's, chunk by chunk, with a 95% interval. Pairing removes the difference between easy and hard
    chunks, which is far larger than the difference between two good quantizations."""
    n = min(len(a), len(b))
    if n < 3:
        return {"n": n}
    d = [x - y for x, y in zip(a[:n], b[:n])]
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    se = sd / math.sqrt(n)
    t = _t95(n - 1)
    base = sum(a[:n]) / n or 1e-9
    wins = sum(x > 0 for x in d)
    return {"n": n, "a_mean": round(base, 5), "b_mean": round(sum(b[:n]) / n, 5), "diff": round(mean, 5), "low": round(mean - t * se, 5),
            "high": round(mean + t * se, 5), "pct": round(mean / base * 100, 1), "pct_low": round((mean - t * se) / base * 100, 1),
            "pct_high": round((mean + t * se) / base * 100, 1), "b_better_chunks": wins}


def verdict(p: dict, min_pct: float = 2.0) -> str:
    """'better', 'worse' or 'same' for b against a. Better means the whole interval is below a and the gain is worth having."""
    if p.get("n", 0) < 3:
        return "unknown"
    if p["low"] > 0 and p["pct"] >= min_pct:
        return "better"
    if p["high"] < 0 and -p["pct"] >= min_pct:
        return "worse"
    return "same"


def _t95(df: int) -> float:
    table = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 12: 2.18, 15: 2.13, 20: 2.09,
             25: 2.06, 30: 2.04, 40: 2.02, 60: 2.00}
    for k in sorted(table):
        if df <= k:
            return table[k]
    return 1.96
