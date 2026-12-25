"""What JARVIS and Edith said to each other, and what each keeps.

Under ``<data>/mentor/``:

- ``sessions/<id>.jsonl``: one conversation, a turn per line
  ``{"who": "edith"|"jarvis", "kind": ..., "text": ..., "data": {...}, "ts"}``
- ``lessons.jsonl``: the lessons JARVIS accepted. ``status``: staged (in a
  session), then applied or dropped by the nightly ``mentor apply``, or
  revoked by the owner. Applied ones are in the live corpus
  (``jarvis.mentor.live``)
- ``unlearn.jsonl``: learned phrasings JARVIS agreed to let go of, the same way
- ``disputes.jsonl``: past turns Edith showed were JARVIS's mistakes
- ``edith-notes.md``: what Edith learned about JARVIS, read by her at the
  start of every session (her memory between sessions)
- ``current``: the id of the session in progress
"""

from __future__ import annotations

import datetime as _dt
import json
import secrets
from pathlib import Path


class Exchange:
    def __init__(self, directory: Path, clock=None) -> None:
        self.dir = Path(directory)
        self._clock = clock or (lambda: _dt.datetime.now(_dt.timezone.utc))

    # -- sessions -----------------------------------------------------------------

    def start(self) -> str:
        # microseconds: sessions sort in the order they were started
        sid = self._clock().strftime("%Y%m%d-%H%M%S-%f") + "-" + secrets.token_hex(2)
        (self.dir / "sessions").mkdir(parents=True, exist_ok=True)
        (self.dir / "sessions" / f"{sid}.jsonl").touch()
        (self.dir / "current").write_text(sid)
        return sid

    def current(self) -> str:
        try:
            sid = (self.dir / "current").read_text().strip()
        except OSError:
            sid = ""
        return sid or self.start()

    def _path(self, sid: str | None) -> Path:
        return self.dir / "sessions" / f"{sid or self.current()}.jsonl"

    def say(self, who: str, kind: str, text: str, /, sid: str | None = None, **data) -> dict:
        turn = {"who": who, "kind": kind, "text": text, "data": data,
                "ts": self._clock().isoformat(timespec="seconds")}
        path = self._path(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(turn, ensure_ascii=False) + "\n")
        return turn

    def turns(self, sid: str | None = None) -> list[dict]:
        try:
            lines = self._path(sid).read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [json.loads(l) for l in lines if l.strip()]

    def sessions(self) -> list[str]:
        return sorted(p.stem for p in (self.dir / "sessions").glob("*.jsonl"))

    # -- what is kept ---------------------------------------------------------------

    def stage(self, verdict: dict, sid: str | None = None) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        entry = {**verdict, "session": sid or self.current(), "status": "staged",
                 "ts": self._clock().isoformat(timespec="seconds")}
        with (self.dir / "lessons.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def stage_unlearn(self, verdict: dict, sid: str | None = None) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        entry = {**verdict, "session": sid or self.current(), "status": "staged",
                 "ts": self._clock().isoformat(timespec="seconds")}
        with (self.dir / "unlearn.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def unlearned(self) -> list[dict]:
        try:
            lines = (self.dir / "unlearn.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [json.loads(l) for l in lines if l.strip()]

    def staged(self) -> list[dict]:
        try:
            lines = (self.dir / "lessons.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [json.loads(l) for l in lines if l.strip()]

    def set_status(self, kind: str, text: str, status: str, reason: str = "") -> int:
        """Mark the entries of ``kind`` ("lessons" or "unlearn") for ``text``
        (case and spacing aside); the file is rewritten whole, atomically.
        Returns how many were marked."""
        from jarvis.mentor.live import norm

        path = self.dir / f"{kind}.jsonl"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return 0
        out, n = [], 0
        for line in lines:
            if not line.strip():
                continue
            e = json.loads(line)
            if norm(e.get("text", "")) == norm(text):
                e["status"] = status
                e["status_reason"] = reason
                e["status_ts"] = self._clock().isoformat(timespec="seconds")
                n += 1
            out.append(json.dumps(e, ensure_ascii=False))
        if n:
            tmp = path.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(l + "\n" for l in out), encoding="utf-8")
            tmp.replace(path)
        return n

    def add_dispute(self, text: str, skill: str, why: str = "") -> None:
        """A past turn Edith showed was JARVIS's mistake: applied to his
        probes in every later session, and for the owner to see."""
        self.dir.mkdir(parents=True, exist_ok=True)
        entry = {"text": text, "skill": skill, "why": why,
                 "ts": self._clock().isoformat(timespec="seconds")}
        with (self.dir / "disputes.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def disputes(self) -> list[dict]:
        try:
            lines = (self.dir / "disputes.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [json.loads(l) for l in lines if l.strip()]

    def notes(self) -> str:
        try:
            return (self.dir / "edith-notes.md").read_text(encoding="utf-8")
        except OSError:
            return ""

    def remember(self, text: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        day = self._clock().strftime("%Y-%m-%d")
        with (self.dir / "edith-notes.md").open("a", encoding="utf-8") as f:
            f.write(f"- {day}: {text.strip()}\n")
