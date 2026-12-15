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
    "cache 0, 32 checkpoints": ["--cache-ram", "0", "--ctx-checkpoints", "32"],
    "cache 0, direct loading": ["--cache-ram", "0", "-lm", "dio"],
    "cache 0, direct, 3 checkpoints": ["--cache-ram", "0", "-lm", "dio", "--ctx-checkpoints", "3"],
    "cache 0, direct, 8-bit keys": ["--cache-ram", "0", "-lm", "dio", "-ctk", "q8_0"],
    "draft layer": ["--cache-ram", "0", "-lm", "dio", "--spec-type", "draft-mtp"],
    "draft from text": ["--cache-ram", "0", "-lm", "dio", "--spec-type", "ngram-mod"],
}

if __name__ == "__main__":
    base, reqs = read_json(ENGINE / "profile.json"), traffic(["original-s11"])[:30]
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
