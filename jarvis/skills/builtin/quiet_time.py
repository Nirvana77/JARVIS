""""Be quiet for an hour" / "you can talk again" (M9): nothing but the
motorcycle alarm is said aloud for a while. Held items are said afterwards,
at the next break."""

from __future__ import annotations

import re

from jarvis.skills.contract import SkillManifest

MANIFEST = SkillManifest(
    name="quiet_time",
    description="Stop announcing alerts and security news for a while, or start again.",
    examples=[
        "be quiet for an hour",
        "quiet for 30 minutes",
        "don't disturb me for two hours",
        "do not disturb",
        "not now jarvis",
        "not now",
        "not right now",
        "quiet please jarvis",
        "stop announcing things",
        "jarvis be quiet",
        "hold the announcements",
        "no announcements for a while",
        "you can talk again",
        "you can speak up again",
        "resume announcements",
    ],
    params={"duration": {"type": "string", "required": False}},
    permissions=frozenset({"fs_write"}),
    voice="jarvis",
)

_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty five": 45,
          "ninety": 90}
_RESUME = re.compile(r"\b(again|resume|carry on|go ahead|back on|unmute)\b", re.IGNORECASE)
_AMOUNT = re.compile(r"\b(\d+(?:\.\d+)?|" + "|".join(sorted(_WORDS, key=len, reverse=True))
                     + r")\s+(minutes?|mins?|hours?|hrs?)\b", re.IGNORECASE)
DEFAULT_MINUTES = 60


def minutes_in(text: str) -> int:
    """"30 minutes" -> 30, "two hours" -> 120, "half an hour" -> 30;
    the default hour when nothing is said."""
    text = text or ""
    if re.search(r"\bhalf an hour\b", text, re.IGNORECASE):
        return 30
    m = _AMOUNT.search(text)
    if not m:
        return DEFAULT_MINUTES
    raw = m.group(1).lower()
    amount = float(raw) if raw[0].isdigit() else _WORDS[raw]
    minutes = amount * (60 if m.group(2).lower().startswith("h") else 1)
    return max(1, min(int(round(minutes)), 24 * 60))


def run(ctx, duration: str = "", **_params) -> str:
    if ctx.attention is None:
        return "I'm not announcing anything on this brain, sir."
    if _RESUME.search(duration or ""):
        return ctx.attention.resume()
    return ctx.attention.quiet(minutes_in(duration))
