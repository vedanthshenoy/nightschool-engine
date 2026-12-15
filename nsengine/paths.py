from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("NSENGINE_HOME", REPO / "work"))


def read_json(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text("utf8"))
    except FileNotFoundError:
        return default


def write_json(p: Path, obj) -> None:
    """Atomic, so a run stopped halfway never leaves half a file."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), "utf8")
    for i in range(5):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:  # antivirus or an indexer holding the file
            time.sleep(0.2 * (i + 1))
    os.replace(tmp, p)


def append(p: Path, **row) -> dict:
    row = {"when": time.strftime("%Y-%m-%d %H:%M"), **row}
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def rows(p: Path) -> list[dict]:
    if not Path(p).exists():
        return []
    return [json.loads(x) for x in Path(p).read_text("utf8").splitlines() if x.strip()]


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "-", s).strip("-")[:80] or "x"


def model_dir(source: Path) -> Path:
    """Everything made from one source model lives together: work/<model>/."""
    stem = re.sub(r"[-_.](BF16|F16|F32|bf16|f16|Q8_0)$", "", Path(source).stem)
    return WORK / "models" / slug(stem)
