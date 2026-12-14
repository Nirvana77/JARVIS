""""Explain it" (M11 part D): more about what JARVIS just announced, from
what the source itself said: the alert's description, cybernews's summary
and CVEs. Said right after an announcement it needs no name, because the
room the announcement was made in listens for a few seconds."""

from __future__ import annotations

from jarvis.skills.contract import SkillManifest

MANIFEST = SkillManifest(
    name="explain_that",
    description="Explain the alert or security story JARVIS just announced.",
    examples=[
        "explain it",
        "explain that",
        "explain that alert",
        "tell me more",
        "tell me more about that",
        "tell me more about that alert",
        "what does that mean",
        "what does that alert mean",
        "more details please",
        "give me the details",
        "what was that about",
        "explain the alert",
    ],
    params={},
    permissions=frozenset({"fs_read"}),
    voice="jarvis",
)


def run(ctx, **_params) -> str:
    if ctx.attention is None:
        return "I'm not announcing anything on this brain, sir."
    return ctx.attention.explain_last()
