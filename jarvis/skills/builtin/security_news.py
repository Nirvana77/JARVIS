"""What the security news has been (M9): cybernews's stories of the last two
days, the ones about the owner's servers first.

The attention loop keeps the digest (``ctx.attention``); this only reads it.
The stories worth interrupting for were said when they came in.
"""

from __future__ import annotations

from jarvis.skills.contract import SkillManifest

MANIFEST = SkillManifest(
    name="security_news",
    description="Read the recent security news from cybernews, the stories about the owner's servers first.",
    examples=[
        "any security news",
        "what is the security news",
        "is there any cyber news",
        "anything in the security news",
        "any news about my servers",
        "what affects my servers",
        "is there anything i should patch",
        "any new vulnerabilities",
        "what's new in cybersecurity",
        "read me the cyber news",
    ],
    params={},
    permissions=frozenset({"fs_read"}),
    voice="jarvis",
)


def run(ctx, **_params) -> str:
    if ctx.attention is None:
        return "I'm not following the security news on this brain, sir."
    return ctx.attention.news_digest()
