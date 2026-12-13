"""Which alarm-stack alerts are firing now (M9), the quiet ones included:
the attention loop keeps every alert it was sent until it resolves."""

from __future__ import annotations

from jarvis.skills.contract import SkillManifest

MANIFEST = SkillManifest(
    name="alert_status",
    description="Say which alerts from the alarm stack are firing right now.",
    examples=[
        "any alerts",
        "are there any alerts",
        "is anything wrong",
        "anything wrong",
        "what alerts are firing",
        "status report",
        "is the motorcycle alarm on",
        "any alarms going off",
        "is everything ok at home",
        "what is broken",
    ],
    params={},
    permissions=frozenset({"fs_read"}),
    voice="jarvis",
)


def run(ctx, **_params) -> str:
    if ctx.attention is None:
        return "I'm not connected to the alarm stack on this brain, sir."
    return ctx.attention.alert_digest()
