"""What to do with one thing worth saying: the M9 decision table.

It is code, not the LLM, so it can be tested and explained
(PRD/milestone-9-screen-and-security-news.md, part D). Every row leans
towards silence; the motorcycle alarm is the one exception (the owner's
choice, 2026-12-13: it interrupts anything, even when he is working on the
bike himself).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

#: bike: a possible theft, interrupts anything · now: speak at once if free ·
#: break: wait for a good moment · digest: never spoken, only when asked
Level = Literal["bike", "now", "break", "digest"]
Decision = Literal["now", "hold", "digest", "away", "drop"]

_SPOKEN = ("bike", "now", "break")


@dataclass
class Item:
    #: what makes it "the same thing": an alert's fingerprint + start, a
    #: story's id + severity. Said once per key, by whichever brain.
    key: str
    kind: Literal["alert", "resolved", "news"]
    level: Level
    #: the sentence to say on its own
    line: str
    #: the short form, for a digest or "while you were out"
    title: str
    created: float
    #: alert: its fingerprint (resolved: the key of the firing it ends);
    #: news: the story id
    ref: str = ""
    read: bool = False
    servers: tuple[str, ...] = field(default_factory=tuple)
    #: M11 part D: what "explain it" says (an alert's description, a story's
    #: summary), and what "silence it" mutes (the alert name, the product)
    detail: str = ""
    topic: str = ""

    def to_json(self) -> dict:
        data = asdict(self)
        data["servers"] = list(self.servers)
        return data

    @classmethod
    def from_json(cls, data: dict) -> "Item":
        data = dict(data)
        data["servers"] = tuple(data.get("servers") or ())
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class Situation:
    """What the owner is doing, as far as JARVIS can tell."""

    home: bool
    #: the phone's do-not-disturb is on
    dnd: bool = False
    #: quiet hours, or "be quiet for an hour"
    quiet: bool = False
    #: a conversation with JARVIS is going on
    in_session: bool = False
    interrupts_last_hour: int = 0
    max_interrupts: int = 2


def decide(item: Item, sit: Situation) -> Decision:
    if item.read:
        return "drop"          # he has seen it in cybernews already
    if item.level == "digest":
        return "digest"
    if not sit.home:
        return "away"          # the phone has the push; kept for "welcome back"
    if item.level == "bike":
        return "now"
    if sit.quiet or sit.dnd or sit.in_session:
        return "hold"
    if item.level == "now" and sit.interrupts_last_hour < sit.max_interrupts:
        return "now"
    return "hold"


def is_spoken(level: str) -> bool:
    return level in _SPOKEN


# -- levels -------------------------------------------------------------------


def level_of_alert(labels: dict) -> Level:
    """The alarm-stack's own labels, used as they are."""
    severity = str(labels.get("severity", "")).lower()
    if labels.get("source") == "swetrack" and severity == "critical":
        return "bike"
    if severity in ("critical", "urgent"):
        return "now"
    if severity == "high":
        return "break"
    return "digest"


def level_of_story(story: dict) -> Level:
    """cybernews already decided what matters: its severity, and whether the
    story is about software on the owner's servers (its inventory) or about
    something he starred."""
    severity = str(story.get("severity", "")).lower()
    mine = bool(story.get("server_hits")) or bool(story.get("important"))
    if severity == "critical":
        return "now" if mine else "break"
    if severity == "high" and mine:
        return "break"
    return "digest"
