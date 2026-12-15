"""Calibration text from your own data, in the model's chat format. Everything stays in data/calib, which git ignores.

  uv run python engine/calib.py      writes data/calib/calib.txt (for the importance matrix) and data/calib/holdout.txt (for measuring)

calib.txt    70% student runs on training tasks, 15% your prompts with Claude's answers, 15% code and tool use from Claude sessions
holdout.txt  student runs on tasks that are still unseen, plus other Claude sessions. Never used for calibration.
"""
import json
import random
import re
import sys
from pathlib import Path

from nightschool.capture import redact
from nightschool.paths import DATA, HARNESSES, read_json

OUT = DATA / "calib"
CHARS = 3.4  # per token, measured on student traffic; only used for the mix
TOKENS = 150_000


def chat(msgs: list[dict]) -> str:
    """Same text as llama-server's /apply-template, with thinking off before each answer the student gives."""
    s = "".join(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in msgs[:-1])
    last = msgs[-1]
    think = "<think>\n\n</think>\n\n" if last["role"] == "assistant" else ""
    return s + f"<|im_start|>{last['role']}\n{think}{last['content'].strip()}<|im_end|>\n"


def student(cases: set[str], task: str) -> list[str]:
    """The last request of every step with its answer: it contains the whole conversation of that step."""
    out, n = [], 0
    for run in sorted((DATA / "tasks" / task / "runs").glob("v*/*")):
        if run.name.rsplit("-s", 1)[0] not in cases or not (run / "score.json").exists():
            continue
        last = None
        for o in map(json.loads, open(run / "trace.jsonl", encoding="utf8")):
            if o["kind"] == "model":
                last = o
            elif last and (o["kind"] in ("step_end", "brief")):
                n += 1
                msgs = last["messages"] + [{"role": "assistant", "content": last["text"]}]
                out.append(chat(msgs if n % 6 == 0 else msgs[1:]))  # the system prompt is always the same: a few copies are enough
                last = None
    return out


def claude() -> list[tuple[str, str]]:
    """(session, text) from Claude Code transcripts: your prompt with the answer, and code that was written."""
    out = []
    files = sorted(DATA.glob("archive/*/projects/**/*.jsonl"), key=lambda p: p.stat().st_size)
    for p in files:
        ask, got = "", 0
        for line in open(p, encoding="utf8", errors="replace"):
            if got >= 14 or len(line) > 400_000:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            m = o.get("message") or {}
            c = m.get("content")
            if o.get("type") == "user" and isinstance(c, str) and not c.startswith("<") and 15 < len(c) < 3000:
                ask = c
            elif o.get("type") == "assistant" and isinstance(c, list):
                for b in c:
                    if b.get("type") == "text" and ask and len(b["text"]) > 80:
                        out.append((p.stem, "prompt", redact(chat([{"role": "user", "content": ask}, {"role": "assistant", "content": b["text"][:3000]}]))))
                        ask, got = "", got + 1
                    elif b.get("type") == "tool_use" and b.get("name") in ("Write", "Edit", "Bash"):
                        i = b["input"]
                        code = i.get("content") or i.get("new_string") or i.get("command") or ""
                        if 300 < len(code):
                            act = json.dumps({"thought": str(i.get("description", "")), "tool": b["name"].lower(), "args": {"path": Path(i.get("file_path", "x")).name, "content": code[:3000]}}, ensure_ascii=False)
                            out.append((p.stem, "code", redact(chat([{"role": "user", "content": "Continue with the next step."}, {"role": "assistant", "content": act}]))))
                            got += 1
    return out


def take(items: list[str], tokens: float) -> list[str]:
    out, n = [], 0
    for x in items:
        if n >= tokens * CHARS:
            break
        out.append(x)
        n += len(x)
    return out


def main():
    rnd = random.Random(7)
    task = next(HARNESSES.glob("*/active.json")).parent.name
    st = read_json(DATA / "tasks" / task / "state.json")
    train, unseen = set(st["train"]), set(st["unseen"])
    mine, held = student(train, task), student(unseen, task)
    rnd.shuffle(mine), rnd.shuffle(held)
    cl = claude()
    ids = sorted({s for s, _, _ in cl})
    rnd.shuffle(ids)
    hold_ids = set(ids[:max(2, len(ids) // 5)])
    part = lambda kind, hold: [t for s, k, t in cl if k == kind and (s in hold_ids) == hold]
    prompts, code, other = part("prompt", False), part("code", False), part("prompt", True) + part("code", True)
    for x in (prompts, code, other):
        rnd.shuffle(x)
    calib = take(mine, TOKENS * .7) + take(prompts, TOKENS * .15) + take(code, TOKENS * .15)
    hold = take(held, 11_000) + take(other, 5_000)
    rnd.shuffle(calib), rnd.shuffle(hold)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calib.txt").write_text("".join(calib), "utf8", newline="\n")
    (OUT / "holdout.txt").write_text("".join(hold), "utf8", newline="\n")
    size = lambda xs: round(sum(map(len, xs)) / CHARS)
    print(json.dumps({"calib_tokens_about": size(calib), "student": size(take(mine, TOKENS * .7)), "prompts": size(take(prompts, TOKENS * .15)),
                      "code": size(take(code, TOKENS * .15)), "holdout_tokens_about": size(hold), "claude_sessions": len(ids), "unseen": sorted(unseen)}))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
