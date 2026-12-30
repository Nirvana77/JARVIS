"""The TV, on or off, through Home Assistant.

Asked on 2026-12-30: "learn how to turn on and off the TV". The owner's is a
Google TV, and Home Assistant's "Android TV Remote" integration (paired once
with the code the TV shows) gives it a ``remote.*`` whose state is whether the
screen is on. The skill switches ``[home] tv``, or else finds it:

- a ``remote.*`` whose name says TV or television;
- failing that, a ``media_player`` that is a TV and can be turned both on and
  off. Music Assistant's and Cast's entities for the same TV cannot be turned
  on, so they are never it.

It reads the state first and does nothing when the TV is already as asked: an
Android TV is switched with its power key, a toggle. "Is the TV on?" is
answered from the state. "Turn on and off the TV" says both, so JARVIS asks
which (``question`` / ``answered``).

Some 15 seconds after it is switched off the TV leaves the network and its
remote is ``unavailable``. With ``[home] tv_mac`` that is taken as off, and
"turn on the TV" sends a Wake-on-LAN packet through Home Assistant, which
turned the owner's on within a second.

**It switches nothing unless the sentence names the TV**, and nothing for a
sentence about learning how to, as ``pc``. Like ``lights`` it uses ``[home]
url`` and ``HA_TOKEN``; errors are logged by type, never with the token.
"""

from __future__ import annotations

import logging
import re

import requests

from jarvis.skills.contract import SkillManifest

log = logging.getLogger(__name__)

_TIMEOUT = 8
#: Home Assistant's MediaPlayerEntityFeature.TURN_ON | TURN_OFF
_SWITCHES = 128 | 256

MANIFEST = SkillManifest(
    name="tv",
    description="Turn the TV on or off through Home Assistant, or say whether it is on.",
    examples=[
        "turn on the tv",
        "turn off the tv",
        "turn on and off the tv",
        "turn the tv on",
        "turn the tv off",
        "switch on the tv",
        "switch off the tv",
        "turn on the television",
        "turn off the television",
        "turn the tv back on",
        "can you turn off the tv",
        "power on the tv",
        "power off the tv",
        "shut off the tv",
        "tv on",
        "tv off",
        "turn off the tv in the living room",
        "is the tv on",
        "is the television off",
    ],
    params={"command": {"type": "string", "required": False}},
    permissions=frozenset({"net"}),
    voice="jarvis",
)

_TV = re.compile(r"\b(?:tv|t\.\s?v|t\sv|telly|television)\b(?!\W+(?:back)?(?:light|lamp|led)s?\b)",
                 re.IGNORECASE)
_TV_NAME = re.compile(r"tv|television", re.IGNORECASE)
_ASKING = re.compile(
    r"^(?:(?:hey\s+)?jarvis[,.]?\s+)?(?:is|are|what|what's|whats|does|did)\b", re.IGNORECASE)
_BOTH = re.compile(r"\bon\s+(?:and|or|and\s+then|then)\s+(?:back\s+)?off\b"
                   r"|\boff\b.*\b(?:and|or|then)\b.*\bon\b", re.IGNORECASE)
_OFF = re.compile(r"\b(?:off|shut\s*down|power\s*down|kill)\b", re.IGNORECASE)
_ON = re.compile(r"\b(?:on|wake|start|power\s*up)\b", re.IGNORECASE)
_LEARNING = re.compile(
    r"^\W*(?:(?:hey\s+)?jarvis\W+)?(?:please\s+)?"
    r"(?:learn|teach|figure\s+out|work\s+out|find\s+out|how\s+(?:do|can|would|should)\s+(?:i|you|we)|how\s+to)\b",
    re.IGNORECASE)


def names_tv(text: str) -> bool:
    return bool(_TV.search(text or ""))


def _on_or_off(text: str) -> str | None:
    if _BOTH.search(text):
        return None
    if _OFF.search(text):
        return "off"
    return "on" if _ON.search(text) else None


def wanted(text: str) -> str | None:
    """"on", "off", "status", or None when the sentence says neither or both."""
    text = (text or "").strip()
    return "status" if _ASKING.match(text) else _on_or_off(text)


def question(params: dict) -> str | None:
    """"Turn on and off the TV" says both, "the TV" neither: which one?"""
    command = str(params.get("command") or "")
    if not names_tv(command) or _LEARNING.match(command) or wanted(command):
        return None
    return "On or off, sir?"


def answered(params: dict, answer: str) -> dict | None:
    want = _on_or_off(answer or "")
    return {**params, "command": f"turn {want} the tv"} if want else None


def find_tv(states: list[dict], configured: str) -> dict | None:
    """``[home] tv`` if set, else the TV's remote, else a TV that switches."""
    if configured:
        return next((s for s in states if s.get("entity_id") == configured), None)
    for s in states:
        eid = str(s.get("entity_id", ""))
        name = (s.get("attributes") or {}).get("friendly_name") or ""
        if eid.startswith("remote.") and _TV_NAME.search(f"{eid.split('.', 1)[1]} {name}"):
            return s
    for s in states:
        attributes = s.get("attributes") or {}
        if (str(s.get("entity_id", "")).startswith("media_player.")
                and attributes.get("device_class") == "tv"
                and int(attributes.get("supported_features") or 0) & _SWITCHES == _SWITCHES):
            return s
    return None


def is_on(state: dict) -> bool:
    """A media player that is on may say so as "idle" or "playing"."""
    return state.get("state") not in ("off", "standby")


def _session():
    return requests.Session()


def run(ctx, command: str = "", **_params) -> str:
    if not names_tv(command):
        return "I only switch the TV when you name it, sir."
    if _LEARNING.match(command):
        return "Tell me plainly to turn the TV on or off, sir, and I will."
    want = wanted(command)
    if want is None:
        return "Shall I turn the TV on or off, sir?"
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
        tv = find_tv(r.json(), ctx.config.home.tv)
        if tv is None:
            return "Home Assistant has no TV I can switch, sir."
        mac = ctx.config.home.tv_mac
        asleep = tv.get("state") in ("unavailable", "unknown", None)
        if asleep and not mac:
            return "Home Assistant can't reach the TV, sir."
        now = "on" if not asleep and is_on(tv) else "off"
        if want == "status":
            return f"The TV is {now}, sir."
        if want == now:
            return f"The TV is already {now}, sir."
        entity = tv["entity_id"]
        service, body = f"{entity.split('.', 1)[0]}/turn_{want}", {"entity_id": entity}
        if asleep:
            service, body = "wake_on_lan/send_magic_packet", {"mac": mac}
        r = http.post(f"{url}/api/services/{service}", headers=headers, json=body, timeout=_TIMEOUT)
        if r.status_code in (401, 403):
            return "Home Assistant refused me, sir."
        r.raise_for_status()
    except requests.RequestException as exc:
        log.warning("tv: Home Assistant failed (%s)", type(exc).__name__)
        return "I can't reach Home Assistant, sir."
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        log.warning("tv: Home Assistant answered oddly (%s)", type(exc).__name__)
        return "Home Assistant gave me an answer I can't read, sir."
    return f"I'm turning the TV {want}, sir."
