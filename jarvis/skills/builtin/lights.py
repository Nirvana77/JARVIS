"""Every light in the house, on or off, through Home Assistant.

Asked as "turn off all my home assistant lights" (or "lights on"): the skill
reads Home Assistant's states, and switches every ``light.*`` that is not
already where it was asked to be — one ``light.turn_off`` / ``light.turn_on``
call naming them. A light Home Assistant cannot reach ("unavailable") is left
alone.

It uses what the attention loop (M9) already has: ``[home] url`` and
``HA_TOKEN`` in ``.env``, on both brains. The token never appears in a log
line or a spoken one: errors are logged by type.

On or off is read from the sentence itself (the slot is the whole utterance,
like ``quiet_time``'s), so "turn on the lights", classified here too, never
turns them off. A sentence with neither asks.
"""

from __future__ import annotations

import logging
import re

import requests

from jarvis.skills.contract import SkillManifest

log = logging.getLogger(__name__)

_TIMEOUT = 8

MANIFEST = SkillManifest(
    name="lights",
    description="Turn every Home Assistant light in the house off, or on.",
    examples=[
        "turn off all my home assistant lights",
        "turn off all the lights",
        "turn off the lights",
        "switch off all the lights",
        "switch the lights off",
        "lights off",
        "lights out",
        "kill the lights",
        "turn all the lights off",
        "turn off every light in the house",
        "turn on all the lights",
        "turn on the lights",
        "switch the lights on",
        "lights on",
        "turn on all my home assistant lights",
    ],
    params={"command": {"type": "string", "required": False}},
    permissions=frozenset({"net"}),
    voice="jarvis",
)

_OFF = re.compile(r"\b(off|out|kill|darken|dark)\b", re.IGNORECASE)
_ON = re.compile(r"\bon\b", re.IGNORECASE)


def wanted(text: str) -> str | None:
    """"off", "on", or None when the sentence says neither."""
    text = text or ""
    if _OFF.search(text):
        return "off"
    if _ON.search(text):
        return "on"
    return None


def _session():
    return requests.Session()


def _count(n: int) -> str:
    return "the one light" if n == 1 else f"{n} lights"


def run(ctx, command: str = "", **_params) -> str:
    want = wanted(command)
    if want is None:
        return "On or off, sir?"
    url = (ctx.config.home.url or "").rstrip("/")
    token = ctx.config.ha_token
    if not url or not token:
        return "I have no Home Assistant to reach from here, sir."

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = _session()
    try:
        r = http.get(f"{url}/api/states", headers=headers, timeout=_TIMEOUT)
        if r.status_code in (401, 403):
            return "Home Assistant refused me, sir."
        r.raise_for_status()
        states = r.json()
        targets = [
            s["entity_id"] for s in states
            if str(s.get("entity_id", "")).startswith("light.")
            and s.get("state") == ("on" if want == "off" else "off")
        ]
        if not targets:
            return f"The lights are all already {want}, sir."
        r = http.post(f"{url}/api/services/light/turn_{want}", headers=headers,
                      json={"entity_id": targets}, timeout=_TIMEOUT)
        if r.status_code in (401, 403):
            return "Home Assistant refused me, sir."
        r.raise_for_status()
    except requests.RequestException as exc:
        log.warning("lights: Home Assistant failed (%s)", type(exc).__name__)
        return "I can't reach Home Assistant, sir."
    except (ValueError, TypeError, KeyError) as exc:
        log.warning("lights: Home Assistant answered oddly (%s)", type(exc).__name__)
        return "Home Assistant gave me an answer I can't read, sir."
    return f"I've turned {want} {_count(len(targets))}, sir."
