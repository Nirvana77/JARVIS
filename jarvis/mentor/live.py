"""What the mentor sessions put into the live corpus (the owner, 2026-12-25:
"Run them nightly and have it do it live").

Only entries ``mentor apply`` marked ``applied`` count: a lesson accepted in a
session is staged until the nightly re-check, and ``mentor revoke`` takes one
back out. Kept light (stdlib only): ``jarvis.learning`` imports it, and the
corpus is built on every start and every retrain.
"""

from __future__ import annotations

import json
from pathlib import Path


def norm(text: str) -> str:
    """The mentor's one way of comparing sentences (the mentee's too): case,
    spacing and a closing . ! ? aside. ``build_corpus`` compares the same way."""
    return " ".join(text.strip().lower().rstrip(".!?").split())


def _entries(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


class MentorLayer:
    def __init__(self, directory: Path | None) -> None:
        #: ``<data>/mentor``; None: nothing (tests, an in-memory orchestrator)
        self.dir = Path(directory) if directory is not None else None

    def _applied(self, name: str) -> list[dict]:
        if self.dir is None:
            return []
        return [e for e in _entries(self.dir / name) if e.get("status") == "applied"]

    def lessons(self) -> list[tuple[str, str]]:
        """(text, skill) of every applied lesson: the corpus's fourth source."""
        return [(e["text"], e["skill"]) for e in self._applied("lessons.jsonl") if e.get("text")]

    def unlearned(self) -> set[str]:
        """Learned phrasings (normalised) the corpus leaves out."""
        return {norm(e["text"]) for e in self._applied("unlearn.jsonl") if e.get("text")}
