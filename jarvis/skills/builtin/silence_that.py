""""Silence it" (M11 part D): what JARVIS just announced is not said again
until tomorrow. It still goes to the digest ("any alerts?"); the motorcycle
alarm is never silenced. For "be quiet for an hour" (everything) see
``quiet_time``."""

from __future__ import annotations

from jarvis.skills.contract import SkillManifest

MANIFEST = SkillManifest(
    name="silence_that",
    description="Stop announcing the alert or story JARVIS just announced, until tomorrow.",
    examples=[
        "silence it",
        "silence that",
        "silence that alert",
        "mute that",
        "mute that alert",
        "mute it",
        "i know about that one",
        "don't tell me about that again",
        "stop telling me about that alert",
        "ignore that alert",
        "i know, stop mentioning it",
        "never mind that alert",
    ],
    params={},
    permissions=frozenset({"fs_write"}),
    voice="jarvis",
)


def run(ctx, **_params) -> str:
    if ctx.attention is None:
        return "I'm not announcing anything on this brain, sir."
    return ctx.attention.silence_last()
