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

Since 2026-12-22 (the owner said "turn on master bedroom light", and the
hall, the bedroom and the Voice PE's ring all came on):

- a light whose name is in the sentence ("bedroom" in "master bedroom
  light", Home Assistant's "Bed room") is the only one switched;
- a device's indicator (the Voice PE's ``LED Ring``, a status LED) is not a
  light of the house: "all the lights" leaves it alone, so the ring no longer
  stays lit after "lights on";
- a question ("which lights are on?", "how many lights are there?", "is the
  bedroom light on?") is answered from the states and switches nothing,
  instead of "On or off, sir?".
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
    description="Turn the Home Assistant lights (all, or one named) off or on, or say which are on.",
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
        "turn on the bedroom light",
        "turn off the bedroom light",
        "switch off the hallway light",
        "which lights are on",
        "how many lights are there",
        "what lights do i have",
        "are any lights on",
        "is the bedroom light on",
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


_QUESTION = re.compile(
    r"^(?:(?:hey\s+)?jarvis[,.]?\s+)?(?:which|what|how\s+many|are|is|any|do|does|tell\s+me|list|show)\b",
    re.IGNORECASE)
_INDICATOR = re.compile(r"\b(?:led\s*ring|ring|indicator|status\s*(?:led|light))\b")
_GENERIC = {"light", "lights", "lamp", "lamps"}


def is_question(text: str) -> bool:
    """Whether the sentence asks about the lights rather than switching them."""
    text = (text or "").strip()
    return text.endswith("?") or bool(_QUESTION.match(text))


def _name(state: dict) -> str:
    name = (state.get("attributes") or {}).get("friendly_name")
    return str(name) if name else str(state.get("entity_id", "")).split(".", 1)[-1].replace("_", " ")


def is_indicator(state: dict) -> bool:
    """A device's own LED (the Voice PE's ring), not a light of the house."""
    words = f"{state.get('entity_id', '')} {_name(state)}".lower().replace("_", " ").replace(".", " ")
    return bool(_INDICATOR.search(words))


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def named_in(text: str, states: list[dict]) -> list[dict]:
    """The lights whose names the sentence says ("bedroom" for "Bed room")."""
    said = _compact(text or "")
    found = []
    for s in states:
        name = _compact(_name(s))
        if len(name) >= 4 and name not in _GENERIC and name in said:
            found.append(s)
    return found


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _is(names: list[str]) -> str:
    return "is" if len(names) == 1 else "are"


def _report(states: list[dict], named: bool) -> str:
    known = [s for s in states if s.get("state") in ("on", "off")]
    if named:
        if not known:
            return f"Home Assistant can't reach {_join([_name(s) for s in states])}, sir."
        return " and ".join(f"{_name(s)} is {s['state']}" for s in known) + ", sir."
    if not known:
        return "Home Assistant has no lights I can see, sir."
    on = [_name(s) for s in known if s["state"] == "on"]
    off = [_name(s) for s in known if s["state"] == "off"]
    head = "You have one light, sir." if len(known) == 1 else f"You have {len(known)} lights, sir."
    if not on:
        return head + (" It is off." if len(known) == 1 else " They are all off.")
    if not off:
        return head + (" It is on." if len(known) == 1 else " They are all on.")
    return f"{head} {_join(on)} {_is(on)} on, and {_join(off)} {_is(off)} off."


def _session():
    return requests.Session()


def _count(n: int) -> str:
    return "the one light" if n == 1 else f"{n} lights"


def run(ctx, command: str = "", **_params) -> str:
    asking = is_question(command)
    want = None if asking else wanted(command)
    if not asking and want is None:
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
        every = [s for s in r.json() if str(s.get("entity_id", "")).startswith("light.")]
        named = named_in(command, every)
        house = [s for s in every if not is_indicator(s)]
        if asking:
            return _report(named or house, bool(named))
        pool = named or house
        targets = [s for s in pool if s.get("state") == ("on" if want == "off" else "off")]
        if not targets:
            if named:
                there = [_name(s) for s in named if s.get("state") == want]
                if there:
                    return f"{_join(there)} {_is(there)} already {want}, sir."
                return f"Home Assistant can't reach {_join([_name(s) for s in named])}, sir."
            return f"The lights are all already {want}, sir."
        r = http.post(f"{url}/api/services/light/turn_{want}", headers=headers,
                      json={"entity_id": [s["entity_id"] for s in targets]}, timeout=_TIMEOUT)
        if r.status_code in (401, 403):
            return "Home Assistant refused me, sir."
        r.raise_for_status()
    except requests.RequestException as exc:
        log.warning("lights: Home Assistant failed (%s)", type(exc).__name__)
        return "I can't reach Home Assistant, sir."
    except (ValueError, TypeError, KeyError) as exc:
        log.warning("lights: Home Assistant answered oddly (%s)", type(exc).__name__)
        return "Home Assistant gave me an answer I can't read, sir."
    if named:
        return f"I've turned {want} {_join([_name(s) for s in targets])}, sir."
    return f"I've turned {want} {_count(len(targets))}, sir."
