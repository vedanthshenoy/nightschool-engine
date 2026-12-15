"""Calibration text from your own work, written in the model's chat format.

Sources, all optional except that at least one must give text:
  claude      Claude Code transcripts in ~/.claude/projects: your prompts with Claude's answers, and code Claude wrote or ran
  nightschool student runs recorded by nightschool-harness (its data/ folder): the exact requests the small model will get
  folder      any folder of code or notes

Two files come out: calib.txt for the importance matrix, holdout.txt for measuring. They never share a session, a task case or a
file, so a model is never judged on text it was calibrated on. Key-shaped strings are removed first.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

CHARS_PER_TOKEN = 3.4
TEXT_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".kt", ".c", ".h", ".cpp", ".cs", ".rb", ".php", ".sh", ".ps1",
            ".sql", ".md", ".txt", ".rst", ".yaml", ".yml", ".toml", ".json", ".html", ".css", ".csv"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".next", "target", ".idea", ".vscode"}

_SECRETS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
               r"|AIza[\w\-]{30,}|xox[abprs]-[\w\-]{10,}|eyJ[\w\-]{10,}\.[\w\-]{10,}\.[\w\-]{10,})"),
    re.compile(r"(?i)\b(bearer\s+)[\w\-.=]{16,}"),
    re.compile(r"(?i)\b((?:api[_-]?key|secret|token|passw(?:or)?d)[\"']?\s*[:=]\s*[\"']?)[^\s\"',;]{6,}"),
]


def redact(s: str) -> str:
    for p in _SECRETS:
        s = p.sub(lambda m: (m.group(1) if p.groups and p is not _SECRETS[1] else "") + "[REDACTED]", s)
    return s


# ---- chat formats

def template_kind(chat_template: str | None) -> str:
    t = chat_template or ""
    for marker, kind in (("<|im_start|>", "chatml"), ("<start_of_turn>", "gemma"), ("<|turn>", "gemma4"), ("<|start_header_id|>", "llama3"),
                         ("<|start_of_role|>", "granite"), ("[INST]", "mistral")):
        if marker in t:
            return kind
    return "chatml"


def render(msgs: list[dict], kind: str = "chatml", think: bool = False) -> str:
    """The conversation as the model sees it. `think` adds the empty thinking block Qwen3-style templates put before an answer when
    thinking is off. Close enough for calibration; llama-server's own template is used when serving."""
    out = []
    for i, m in enumerate(msgs):
        role, c = m["role"], m["content"].strip()
        if kind == "chatml":
            pre = "<think>\n\n</think>\n\n" if think and role == "assistant" and i == len(msgs) - 1 else ""
            out.append(f"<|im_start|>{role}\n{pre}{c}<|im_end|>\n")
        elif kind in ("gemma", "gemma4"):
            r = "model" if role == "assistant" else "user"
            out.append(f"<start_of_turn>{r}\n{c}<end_of_turn>\n" if kind == "gemma" else f"<|turn>{r}\n{c}<turn|>\n")
        elif kind == "llama3":
            out.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{c}<|eot_id|>")
        elif kind == "granite":
            out.append(f"<|start_of_role|>{role}<|end_of_role|>{c}<|end_of_text|>\n")
        elif kind == "mistral":
            out.append(f"[INST]{c}[/INST]" if role != "assistant" else f"{c}</s>")
    return "".join(out)


# ---- sources: each gives (group, kind, messages)

def from_claude(root: Path, per_session: int = 14) -> list[tuple[str, str, list[dict]]]:
    """Your prompt with the answer that followed, and code from Write, Edit and Bash calls, as if the model had written it."""
    out = []
    for p in sorted(Path(root).glob("**/*.jsonl"), key=lambda p: p.stat().st_size):
        ask, got = "", 0
        try:
            lines = open(p, encoding="utf8", errors="replace")
        except OSError:
            continue
        for line in lines:
            if got >= per_session or len(line) > 400_000:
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
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "text" and ask and len(b.get("text", "")) > 80:
                        out.append((p.stem, "prompt", [{"role": "user", "content": ask}, {"role": "assistant", "content": b["text"][:3000]}]))
                        ask, got = "", got + 1
                    elif b.get("type") == "tool_use" and b.get("name") in ("Write", "Edit", "Bash"):
                        i = b.get("input") or {}
                        code = i.get("content") or i.get("new_string") or i.get("command") or ""
                        if len(code) > 300:
                            act = json.dumps({"thought": str(i.get("description", "")), "tool": b["name"].lower(),
                                              "args": {"path": Path(i.get("file_path", "x")).name, "content": code[:3000]}}, ensure_ascii=False)
                            out.append((p.stem, "code", [{"role": "user", "content": "Continue with the next step."}, {"role": "assistant", "content": act}]))
                            got += 1
    return out


def from_nightschool(data: Path) -> tuple[list, list]:
    """(train, held) from student runs. The last request of each step holds that step's whole conversation. A task's unseen cases go
    to the holdout, so the measurement is on requests the calibration never saw."""
    train, held = [], []
    for state in Path(data).glob("tasks/*/state.json"):
        st = json.loads(state.read_text("utf8"))
        unseen = set(st.get("unseen", []))
        for trace in sorted(state.parent.glob("runs*/*/*/trace.jsonl")):
            case = trace.parent.name.rsplit("-s", 1)[0]
            if not (trace.parent / "score.json").exists():
                continue
            last, n = None, 0
            for o in map(json.loads, open(trace, encoding="utf8")):
                if o.get("kind") == "model":
                    last = o
                elif last and o.get("kind") in ("step_end", "brief"):
                    n += 1
                    msgs = last["messages"] + [{"role": "assistant", "content": last["text"]}]
                    item = (f"{state.parent.name}/{case}", "student", msgs if n % 6 == 0 else msgs[1:])  # the system prompt repeats: a few copies do
                    (held if case in unseen else train).append(item)
                    last = None
    return train, held


def from_folder(root: Path, piece: int = 3000) -> list:
    out = []
    root = Path(root)
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in TEXT_EXT or SKIP_DIRS & set(p.relative_to(root).parts) or p.stat().st_size > 400_000:
            continue
        try:
            text = p.read_text("utf8")
        except (UnicodeDecodeError, OSError):
            continue
        for i in range(0, min(len(text), piece * 4), piece):
            chunk = text[i:i + piece]
            if len(chunk) > 200:
                out.append((str(p.relative_to(root)), "file", [{"role": "user", "content": f"Show {p.name}."}, {"role": "assistant", "content": chunk}]))
    return out


def take(items: list[str], tokens: float) -> list[str]:
    out, n = [], 0
    for x in items:
        if n >= tokens * CHARS_PER_TOKEN:
            break
        out.append(x)
        n += len(x)
    return out


def build(out: Path, *, claude: Path | None = None, nightschool: Path | None = None, folder: Path | None = None,
          kind: str = "chatml", think: bool = False, tokens: int = 150_000, holdout_tokens: int = 16_000, seed: int = 7) -> dict:
    rnd = random.Random(seed)
    text = lambda msgs: redact(render(msgs, kind, think))
    pools: dict[str, tuple[list, list]] = {}  # name -> (train texts, held texts)

    def split(items: list, share_held: float = 0.2):
        groups = sorted({g for g, _, _ in items})
        rnd.shuffle(groups)
        held = set(groups[:max(1, int(len(groups) * share_held))]) if len(groups) > 1 else set()
        tr = [text(m) for g, _, m in items if g not in held]
        he = [text(m) for g, _, m in items if g in held]
        rnd.shuffle(tr), rnd.shuffle(he)
        return tr, he

    if nightschool:
        tr, he = from_nightschool(nightschool)
        if tr:
            if not he:
                tr, he = split([x for x in tr])
            else:
                tr, he = [text(m) for _, _, m in tr], [text(m) for _, _, m in he]
                rnd.shuffle(tr), rnd.shuffle(he)
            pools["student runs"] = (tr, he)
    if claude:
        items = from_claude(claude)
        for k in ("prompt", "code"):
            got = [x for x in items if x[1] == k]
            if got:
                pools[f"claude {k}s"] = split(got)
    if folder:
        got = from_folder(folder)
        if got:
            pools["folder"] = split(got)
    if not pools:
        raise SystemExit("No calibration text found. Point --claude, --nightschool or --folder at your own work.")
    share = {"student runs": .7, "claude prompts": .15, "claude codes": .15, "folder": .3}
    total = sum(share[k] for k in pools)
    calib, hold, sizes = [], [], {}
    for k, (tr, he) in pools.items():
        part = take(tr, tokens * share[k] / total)
        calib += part
        hold += take(he, holdout_tokens * share[k] / total)
        sizes[k] = round(sum(map(len, part)) / CHARS_PER_TOKEN)
    rnd.shuffle(calib), rnd.shuffle(hold)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calib.txt").write_text("".join(calib), "utf8", newline="\n")
    (out / "holdout.txt").write_text("".join(hold), "utf8", newline="\n")
    info = {"calib_tokens_about": round(sum(map(len, calib)) / CHARS_PER_TOKEN), "holdout_tokens_about": round(sum(map(len, hold)) / CHARS_PER_TOKEN),
            "by_source": sizes, "format": kind}
    (out / "calib.json").write_text(json.dumps(info, indent=1), "utf8")
    return info
