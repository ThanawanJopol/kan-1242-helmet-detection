"""Provenance helpers shared by every ERA training project.

Every training and evaluation run writes: the git revision of this repo, the SHA-256 of the
annotation or sample files it read, and the SHA-256 of the model file it produced or scored.
Two people running the same command on the same data must be able to prove that they
compared the same thing.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_revision(start: Path | None = None) -> str:
    """Return the git HEAD of the folder of this file, or 'unknown' outside a git checkout."""
    folder = Path(start) if start else Path(__file__).resolve().parent
    try:
        return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # not a git checkout, or git missing
        return "unknown"


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
