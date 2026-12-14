"""Benchmark a profile on real student traffic: replays recorded requests in order, so prompt-cache reuse counts.

  uv run python engine/bench.py                          current profile.json
  uv run python engine/bench.py engine/my-profile.json   a candidate
Add --record to append the result to engine/results.jsonl.
"""
import json
import statistics as st
import sys
import time
from pathlib import Path

from nightschool.paths import DATA, ENGINE, read_json
from nightschool.server import Server


def requests(limit=60):
    """Whole attempts, newest first, spread over tasks. Requests keep their recorded order within an attempt."""
    traces = sorted((DATA / "tasks").glob("*/runs/*/*/trace.jsonl"), key=lambda p: -p.stat().st_mtime)
    out = []
    for t in traces[::max(1, len(traces) // 8)]:
        out += [o for o in map(json.loads, open(t, encoding="utf8")) if o["kind"] == "model"]
        if len(out) >= limit:
            break
    return out[:limit]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    prof = read_json(Path(args[0]) if args else ENGINE / "profile.json")
    reqs = requests()
    if not reqs:
        sys.exit("No recorded student traffic yet. Run a night first.")
    rows = []
    with Server(prof) as s:
        for o in reqs:
            r = s.chat(o["messages"], o["schema"], seed=1, max_tokens=o["max_tokens"])
            rows.append({**r["timings"], "wall": r["seconds"], "same": r["text"] == o["text"]})
    new, gen = sum(r["prompt_n"] for r in rows), sum(r["predicted_n"] for r in rows)
    res = {"profile": prof["name"], "when": time.strftime("%Y-%m-%d %H:%M"), "requests": len(rows),
           "seconds_per_action": round(sum(r["wall"] for r in rows) / len(rows), 2),
           "median_ttft_ms": round(st.median(r["prompt_ms"] for r in rows)),
           "prefill_tps": round(new / sum(r["prompt_ms"] for r in rows) * 1000), "decode_tps": round(gen / sum(r["predicted_ms"] for r in rows) * 1000, 1),
           "cache_hit": round(sum(r.get("cache_n", 0) for r in rows) / (sum(r.get("cache_n", 0) for r in rows) + new), 3),
           "draft_accept": round(sum(r.get("draft_n_accepted", 0) for r in rows) / max(1, sum(r.get("draft_n", 0) for r in rows)), 3)}
    print(json.dumps(res, indent=1))
    if "--record" in sys.argv:
        with open(ENGINE / "results.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
