"""How little memory can the server live with, without getting slower? Same model, different settings, one recorded run."""
import json
import sys

sys.path.insert(0, __file__.rsplit("engine", 1)[0] + "engine")
from bench import bench, merge, traffic  # noqa: E402

from nightschool.paths import ENGINE, read_json  # noqa: E402

TRY = {
    "now": [],
    "cache 0": ["--cache-ram", "0"],
    "cache 200": ["--cache-ram", "200"],
    "cache 1024": ["--cache-ram", "1024"],
    "cache 200, 4 checkpoints": ["--cache-ram", "200", "--ctx-checkpoints", "4"],
    "cache 0, 32 checkpoints": ["--cache-ram", "0", "--ctx-checkpoints", "32"],
    "no mmap": ["--no-mmap"],
    "8-bit KV": ["-ctk", "q8_0", "-ctv", "q8_0"],
}

if __name__ == "__main__":
    base, reqs = read_json(ENGINE / "profile.json"), traffic(["original-s11"])
    only = sys.argv[1:]
    for name, args in TRY.items():
        if only and name not in only:
            continue
        try:
            r = bench(merge({**base, "name": name}, {"args+": args}), reqs)
        except RuntimeError as e:
            r = {"profile": name, "failed": str(e)[-300:]}
        print(json.dumps(r), flush=True)
        with open(ENGINE / "results.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps({**r, "args": args}) + "\n")
