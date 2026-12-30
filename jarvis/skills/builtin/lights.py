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

Since 2026-12-30 (the owner: "learn how to adjust the brightness of all the
lights"), brightness too:

- a level ("to 50 percent", "half", "full") sets every light asked for, and
  switches on those that are off: the owner's choice. Zero is off;
- a step ("brighter", "dim the lights", "down by 20 percent") moves each
  light that is on from where it is, never below 1 percent;
- with neither, JARVIS asks "How bright, sir?" (``question`` / ``answered``,
  which the orchestrator calls before it runs the skill);
- "how bright are the lights?" is answered from the states.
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
    description="Turn the Home Assistant lights (all, or one named) off or on, set or change their "
                "brightness, or say which are on and how bright.",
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
        "adjust the brightness of all the lights",
        "change the brightness of the lights",
        "set the brightness to 40 percent",
        "set the brightness of all the lights to 50 percent",
        "set all the lights to 30 percent",
        "set the bedroom light to 20 percent",
        "turn the lights down to 10 percent",
        "dim the lights",
        "dim the bedroom light",
        "make the lights brighter",
        "make the lights dimmer",
        "turn up the lights",
        "increase the brightness",
        "lower the brightness of the lights",
        "lights at full brightness",
        "how bright are the lights",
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
    r"^(?:(?:hey\s+)?jarvis[,.]?\s+)?(?:which|what|how\s+(?:many|bright|dim)|are|is|any|do|does|tell\s+me|list|show)\b",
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


# -- brightness ----------------------------------------------------------------

#: how far "brighter" goes, and "a bit brighter", in percent of full
STEP, SMALL_STEP = 25, 10
#: as dim as a light goes without being off
MIN_LEVEL = 1

_ONES = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * n for n, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_HUNDRED = re.compile(r"\b(?:(?:a|one|1)\s+)?hundred\b")
_TENS_ONES = re.compile(rf"\b({'|'.join(_TENS)})(?:[\s-]+({'|'.join(list(_ONES)[1:10])}))?\b")
_SMALL = re.compile(rf"\b({'|'.join(_ONES)})\b")

#: "in 5 minutes", "at 10 pm": a number, but a time
_TIME = re.compile(r"\b\d+(?::\d+)?\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|am|pm|a\.m|p\.m|o'?clock)\b")
_ABOUT = r"(?:(?:about|around|roughly|like|maybe|say)\s+)?"
_PERCENT = re.compile(r"\b(\d+)(?:\.\d+)?\s*(?:%|per\s*cent\b)")
_TO = re.compile(rf"\bto\s+{_ABOUT}(\d+)\b")
_BY = re.compile(rf"\bby\s+{_ABOUT}(\d+)\b")
_AT = re.compile(rf"\b(?:brightness(?:\s+level)?(?:\s+at)?|at)\s+{_ABOUT}(\d+)\b")

_LIGHT = re.compile(r"\b(?:lights?|lamps?|lighting)\b")
_BRIGHTNESS = re.compile(r"\bbrightness\b")
_OUTRIGHT_OFF = re.compile(r"\b(?:off|out|kill|shut)\b")
_FULL = re.compile(r"\b(?:max|maximum|fully|brightest)\b|\b(?:to|at)\s+full\b|\bfull\s+(?:brightness|power|blast)\b"
                   r"|\ball\s+the\s+way\s+up\b|\bas\s+bright\s+as\b")
_LEAST = re.compile(r"\b(?:min|minimum|lowest|dimmest)\b|\ball\s+the\s+way\s+down\b|\bas\s+(?:dim|low)\s+as\b")
_HALF = re.compile(r"\b(?:to|at)\s+half\b|\bhalf\s*(?:way|brightness|power)\b")
_UP = re.compile(r"\b(?:brighter|brighten|raise|increase)\b")
_DOWN = re.compile(r"\b(?:dim|dimmer|dimming|lower|decrease|reduce)\b")
_TURN_UP, _TURN_DOWN = re.compile(r"(?<!light )\bup\b"), re.compile(r"\bdown\b")
_A_BIT = re.compile(r"\b(?:bit|little|slightly|touch|tad)\b")


def _digits(text: str) -> str:
    """"Seventy-five percent" -> "75 percent"."""
    text = _HUNDRED.sub("100", (text or "").lower())
    text = _TENS_ONES.sub(lambda m: str(_TENS[m[1]] + _ONES.get(m[2] or "", 0)), text)
    return _SMALL.sub(lambda m: str(_ONES[m[1]]), text)


def _level(text: str) -> int | None:
    """The level a sentence (``_digits`` of one) sets, 0 to 100."""
    found = _TO.search(text) or _PERCENT.search(text)
    if found is None and _BRIGHTNESS.search(text):
        found = _AT.search(text)
    if found is not None:
        return min(100, int(found[1]))
    for pattern, level in ((_FULL, 100), (_LEAST, MIN_LEVEL), (_HALF, 50)):
        if pattern.search(text):
            return level
    return None


def brightness(command: str) -> tuple[str, int] | None:
    """What the sentence wants of the brightness: ``("to", 50)``, ``("by", -25)``,
    ``("ask", 0)`` when it says brightness but not how much, or None when it is
    not about brightness ("turn off the lights")."""
    text = _TIME.sub(" ", _digits(command))
    about = bool(_BRIGHTNESS.search(text))
    if _OUTRIGHT_OFF.search(text):
        return None
    way = 1 if _UP.search(text) else -1 if _DOWN.search(text) else 0
    if not way and (about or (_LIGHT.search(text) and not _ON.search(text))):
        way = 1 if _TURN_UP.search(text) else -1 if _TURN_DOWN.search(text) else 0
    by = _BY.search(text)
    if way and not by and not _TO.search(text) and not re.search(r"\bat\s+\d", text):
        by = _PERCENT.search(text)  # "dim the lights 20 percent"
    if way and by:
        return "by", way * min(100, int(by[1]))
    level = _level(text)
    if level is not None:
        return "to", level
    if way:
        return "by", way * (SMALL_STEP if _A_BIT.search(text) else STEP)
    return ("ask", 0) if about else None


def question(params: dict) -> str | None:
    """What to ask before running: "adjust the brightness" says no level."""
    command = str(params.get("command") or "")
    if is_question(command) or brightness(command) != ("ask", 0):
        return None
    return "How bright, sir?"


def answered(params: dict, answer: str) -> dict | None:
    """``params`` with the answer to ``question`` in it ("fifty", "half", "a bit
    brighter"), or None when the answer has no level either."""
    said = _TIME.sub(" ", _digits(answer)).strip(" .,!?")
    number = re.search(r"\b\d+\b", said)
    words = f"to {said}" if re.match(r"(?:half|full)\b", said) else said
    if number and not (_UP.search(said) or _DOWN.search(said)):
        words = f"to {number[0]} percent"
    command = f"{params.get('command') or ''} {words}".strip()
    wants = brightness(command)
    if wants is None or wants[0] == "ask":
        return None
    return {**params, "command": command}


def _percent(state: dict) -> int | None:
    """How bright a light that is on is, in percent; None when it doesn't say."""
    value = (state.get("attributes") or {}).get("brightness")
    if state.get("state") != "on" or not isinstance(value, (int, float)):
        return None
    return max(MIN_LEVEL, round(value * 100 / 255))


def _dimmable(state: dict) -> bool:
    modes = (state.get("attributes") or {}).get("supported_color_modes")
    return not modes or any(m not in ("onoff", "unknown") for m in modes)


def _how_bright(pool: list[dict]) -> str:
    parts = []
    for s in pool:
        if s.get("state") not in ("on", "off"):
            continue
        level = _percent(s)
        parts.append(f"{_name(s)} is {s['state']}" if level is None else f"{_name(s)} is at {level} percent")
    if not parts:
        return "Home Assistant has no lights I can see, sir."
    return f"{_join(parts)}, sir."


def _plan(pool: list[dict], kind: str, amount: int, named: bool) -> tuple[dict[int, list[dict]], str]:
    """The lights to set, by level, and the line to say (without a call when
    there are none to set)."""
    reachable = [s for s in pool if s.get("state") in ("on", "off")]
    if not reachable:
        if named:
            return {}, f"Home Assistant can't reach {_join([_name(s) for s in pool])}, sir."
        return {}, "Home Assistant has no lights I can reach, sir."
    able = [s for s in reachable if _dimmable(s)]
    if not able:
        return {}, f"{_join([_name(s) for s in reachable])} can't be dimmed, sir."

    def which(states: list[dict]) -> str:
        return _join([_name(s) for s in states]) if named else _count(len(states))

    if kind == "to":
        return {amount: able}, f"I've set {which(able)} to {amount} percent, sir."
    lit = [s for s in able if _percent(s) is not None]
    if not lit:
        return {}, (f"{_join([_name(s) for s in able])} {_is(able)} off, sir." if named
                    else "The lights are off, sir.")
    levels: dict[int, list[dict]] = {}
    for s in lit:
        new = max(MIN_LEVEL, min(100, _percent(s) + amount))
        if new != _percent(s):
            levels.setdefault(new, []).append(s)
    if not levels:
        return {}, (f"That is as {'bright' if amount > 0 else 'dim'} as "
                    f"{'it goes' if len(lit) == 1 else 'they go'}, sir.")
    moved = [s for states in levels.values() for s in states]
    to = f" to {next(iter(levels))} percent" if len(levels) == 1 else ""
    return levels, f"I've {'brightened' if amount > 0 else 'dimmed'} {which(moved)}{to}, sir."


def _session():
    return requests.Session()


def _count(n: int) -> str:
    return "the one light" if n == 1 else f"{n} lights"


def run(ctx, command: str = "", **_params) -> str:
    asking = is_question(command)
    bright = None if asking else brightness(command)
    if bright == ("ask", 0):
        return "How bright, sir?"
    if bright == ("to", 0):
        want, bright = "off", None
    else:
        want = None if asking else wanted(command)
    if not asking and want is None and bright is None:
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
        pool = named or house
        if asking:
            if re.search(r"\b(?:how\s+(?:bright|dim)|brightness)\b", command, re.IGNORECASE):
                return _how_bright(pool)
            return _report(pool, bool(named))
        if bright is not None:
            levels, line = _plan(pool, *bright, bool(named))
            for level, states in levels.items():
                r = http.post(f"{url}/api/services/light/turn_on", headers=headers,
                              json={"entity_id": [s["entity_id"] for s in states],
                                    "brightness_pct": level}, timeout=_TIMEOUT)
                if r.status_code in (401, 403):
                    return "Home Assistant refused me, sir."
                r.raise_for_status()
            return line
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
