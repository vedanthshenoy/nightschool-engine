from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(os.environ.get("NIGHTSCHOOL_HOME", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"
ENGINE = ROOT / "engine"
HARNESSES = ROOT / "harnesses"


def read_json(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text("utf8"))
    except FileNotFoundError:
        return default


def write_json(p: Path, obj) -> None:
    """Atomic, so a run killed in the middle of the night never leaves half a file."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), "utf8")
    for i in range(5):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:  # antivirus or indexer holding the file
            time.sleep(0.2 * (i + 1))
    os.replace(tmp, p)


def write_tree(root: Path, files: list[dict]) -> None:
    from .sandbox import safe_path
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = safe_path(root, f["path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(f["content"], "utf8", newline="\n")
