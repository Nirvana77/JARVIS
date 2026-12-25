"""JARVIS on himself: what went wrong lately, from his own interaction log.

Pure: takes the log's records (``InteractionLog.records()``), returns a
`Digest`; nothing is read or written here.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections import Counter
from dataclasses import dataclass, field

#: paths a turn takes when JARVIS did not simply understand it
UNCLEAR_PATHS = frozenset({"unknown", "answer", "plan", "mishear", "build"})
#: paths that say the turn before was wrong
CORRECTION_PATHS = frozenset({"correction", "retry"})
#: a confusion: the runner-up was this close to the label that won
CLOSE = 0.15


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", (text or "").lower())).strip()


def _ts(record: dict) -> _dt.datetime | None:
    try:
        return _dt.datetime.fromisoformat(str(record.get("ts", "")))
    except ValueError:
        return None


@dataclass
class Unclear:
    heard: str
    times: int
    path: str
    label: str
    confidence: float
    runner_up: tuple[str, float] | None
    said: str
    declined: bool


@dataclass
class Digest:
    days: int
    turns: int
    understood: int
    unclear: list[Unclear] = field(default_factory=list)
    corrections: list[dict] = field(default_factory=list)
    confusions: list[tuple[str, str, int]] = field(default_factory=list)
    builtin_failures: list[str] = field(default_factory=list)
    #: heard -> how he takes it today ("now: pc 0.70"): filled in by the CLI
    now: dict[str, str] = field(default_factory=dict)
    #: phrasings learned from use unlike the rest of their skill (CLI)
    suspects: list[tuple[str, str, float, str]] = field(default_factory=list)

    def questions(self, n: int = 5) -> list[str]:
        """What JARVIS would like to know, in his words."""
        out = []
        for u in self.unclear[:n]:
            what = {
                "unknown": "I had no idea what to do",
                "answer": "I answered it myself, without a skill",
                "plan": "I tried to plan it as other commands",
                "mishear": "I guessed it was a mishearing",
                "build": "I set out to learn a new skill for it",
            }.get(u.path, f"it took the {u.path} path")
            times = "once" if u.times == 1 else f"{u.times} times"
            near = (f" My nearest skill was {u.runner_up[0]} ({u.runner_up[1]:.2f})."
                    if u.runner_up else "")
            out.append(f"I heard {u.heard!r} {times}, and {what}.{near} Which skill was meant, if any?")
        for text, label, _sim, _near in self.suspects[:3]:
            out.append(f"I learned {text!r} as {label}, and it is unlike my other {label} examples."
                       " Was that a mistake?")
        for label, other, n_ in self.confusions[:3]:
            out.append(f"I keep weighing {label} against {other} ({n_} times). What tells them apart?")
        return out

    def as_text(self) -> str:
        lines = [
            f"JARVIS's own report, last {self.days} days: {self.turns} turns, "
            f"{self.understood} understood at once.",
        ]
        if self.unclear:
            lines.append("\nWhat I did not understand (most often first):")
            for u in self.unclear:
                ru = f", runner-up {u.runner_up[0]} {u.runner_up[1]:.2f}" if u.runner_up else ""
                tag = " [declined]" if u.declined else ""
                lines.append(f"- x{u.times} {u.heard!r} -> {u.path}, {u.label} {u.confidence:.2f}{ru}{tag}"
                             f" | I said: {u.said[:100]!r}")
                if u.heard in self.now:
                    lines.append(f"    {self.now[u.heard]}")
        if self.corrections:
            lines.append("\nWhere I was corrected or asked again:")
            for c in self.corrections:
                lines.append(f"- {c.get('heard')!r} ({c.get('path')}) -> {c.get('label')} | "
                             f"I said: {str(c.get('said', ''))[:100]!r}")
        if self.confusions:
            lines.append("\nSkills I confuse (label vs. close runner-up):")
            lines.extend(f"- {a} vs {b}: {n} times" for a, b, n in self.confusions)
        if self.builtin_failures:
            lines.append("\nBuiltins that failed in use:")
            lines.extend(f"- {f}" for f in self.builtin_failures)
        if self.suspects:
            lines.append("\nPhrasings I learned from use that look like nothing else of their skill"
                         " (were they mistakes?):")
            lines.extend(f"- {t!r} under {l} (nearest: {n!r}, {sim:.2f})" for t, l, sim, n in self.suspects)
        qs = self.questions()
        if qs:
            lines.append("\nMy questions for you:")
            lines.extend(f"{i}. {q}" for i, q in enumerate(qs, 1))
        return "\n".join(lines)


def build_digest(records: list[dict], *, now: _dt.datetime, days: int = 7,
                 builtin_failures: list[str] = (), limit: int = 15) -> Digest:
    since = now - _dt.timedelta(days=days)
    recent = [r for r in records if (_ts(r) or now) >= since]
    groups: dict[str, list[dict]] = {}
    corrections, confusions = [], Counter()
    understood = 0
    for r in recent:
        path = r.get("path") or ""
        label = r.get("label") or ""
        conf = float(r.get("confidence") or 0.0)
        runner = r.get("runner_up")
        if path == "direct" and r.get("outcome") == "ok":
            understood += 1
        if path in UNCLEAR_PATHS or r.get("outcome") == "declined":
            if r.get("heard"):
                groups.setdefault(_norm(r["heard"]), []).append(r)
        if path in CORRECTION_PATHS:
            corrections.append(r)
        if (label and label != "unknown" and isinstance(runner, (list, tuple)) and len(runner) == 2
                and conf - float(runner[1]) < CLOSE):
            confusions[tuple(sorted((label, str(runner[0]))))] += 1
    unclear = []
    for rs in groups.values():
        last = rs[-1]
        runner = last.get("runner_up")
        unclear.append(Unclear(
            heard=last.get("heard", ""), times=len(rs), path=last.get("path") or "",
            label=last.get("label") or "", confidence=float(last.get("confidence") or 0.0),
            runner_up=(str(runner[0]), float(runner[1])) if isinstance(runner, (list, tuple)) and len(runner) == 2 else None,
            said=str(last.get("said") or ""), declined=any(r.get("outcome") == "declined" for r in rs),
        ))
    unclear.sort(key=lambda u: (-u.times, u.heard))
    return Digest(
        days=days, turns=len(recent), understood=understood, unclear=unclear[:limit],
        corrections=corrections[-limit:],
        confusions=[(a, b, n) for (a, b), n in confusions.most_common(5)],
        builtin_failures=list(builtin_failures)[-limit:],
    )
