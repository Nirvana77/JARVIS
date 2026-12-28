"""The desktop PC, off, on or restarted, through Home Assistant.

Asked on 2026-12-24: "turn off my PC and turn it back on or restart it using
the home assistant". Home Assistant has the PC as a switch
(``switch.desktop_pc``: on sends a Wake-on-LAN packet, off runs its shutdown
command, and its state is whether the PC answers on the network). The skill
finds that switch, ``[home] pc`` or else the one switch whose name says PC,
computer or desktop, and:

- "turn off my PC" calls ``switch.turn_off``, "turn on my PC" ``switch.turn_on``;
- "restart my PC" (or "turn it off and back on") runs the Home Assistant
  script ``script.restart_<switch>``: off, wait until it is down, wait a
  little more, on again. The script is Home Assistant's to carry out, so the
  turn does not wait two minutes for a reboot. If Home Assistant has no such
  script, the skill writes it there first (the config API; the owner's token
  is an admin's). A PC that is already off is simply turned on;
- "is my PC on?" is answered from the switch's state and switches nothing.

**It switches nothing unless the sentence names the PC** ("pc", "computer",
"desktop"…): a sentence misheard or misclassified as this skill must never
shut the owner's machine down with their work on it.

Like ``lights`` it uses ``[home] url`` and ``HA_TOKEN``; the token never
appears in a log line or a spoken one: errors are logged by type.
"""

from __future__ import annotations

import logging
import re

import requests

from jarvis.skills.contract import SkillManifest

log = logging.getLogger(__name__)

_TIMEOUT = 8

MANIFEST = SkillManifest(
    name="pc",
    description="Turn the desktop PC off, on, or restart it through Home Assistant, or say whether it is on.",
    examples=[
        "turn off my pc and turn it back on or restart it using the home assistant",
        "turn off my pc and turn it back on",
        "restart my pc",
        "restart my computer",
        "reboot my pc",
        "reboot the computer",
        "restart the desktop",
        "turn off my pc",
        "turn off my computer",
        "shut down my pc",
        "shut down the computer",
        "power off my pc",
        "switch off my computer",
        "turn on my pc",
        "turn on my computer",
        "turn my pc back on",
        "wake up my pc",
        "wake my computer",
        "boot up my pc",
        "start my computer",
        "power on the desktop",
        "is my pc on",
        "is the computer running",
        "is my computer off",
    ],
    params={"command": {"type": "string", "required": False}},
    permissions=frozenset({"net"}),
    voice="jarvis",
)

_PC = re.compile(r"\b(?:pc|p\s?c|computer|desktop|workstation|rig)\b", re.IGNORECASE)
_PC_SWITCH = re.compile(r"\b(?:pc|computer|desktop|workstation)\b")
_ASKING = re.compile(
    r"^(?:(?:hey\s+)?jarvis[,.]?\s+)?(?:is|are|what|what's|whats|does|did|how)\b", re.IGNORECASE)
_RESTART = re.compile(r"\b(?:restart|reboot|re-boot|reset|power[\s-]?cycle|cycle)\b"
                      r"|\b(?:off|down)\b.*\bon\b", re.IGNORECASE)
_OFF = re.compile(r"\b(?:off|shut\s*down|shutdown|power\s*down)\b", re.IGNORECASE)
_ON = re.compile(r"\b(?:on|wake|boot|start|power\s*up|start\s*up)\b", re.IGNORECASE)


#: A sentence about learning or how to (2026-12-28: "Learn with Edith how to
#: fix the PC and turn it back on and off again" shut the PC down): never a
#: switch, whatever the classifier said.
_LEARNING = re.compile(
    r"^\W*(?:(?:hey\s+)?jarvis\W+)?(?:please\s+)?"
    r"(?:learn|teach|figure\s+out|work\s+out|find\s+out|how\s+(?:do|can|would|should)\s+(?:i|you|we)|how\s+to)\b",
    re.IGNORECASE)


def wanted(text: str) -> str | None:
    """"restart", "off", "on", "status", or None when the sentence says none."""
    text = (text or "").strip()
    if _ASKING.match(text):
        return "status"
    if _RESTART.search(text):
        return "restart"
    if _OFF.search(text):
        return "off"
    if _ON.search(text):
        return "on"
    if text.endswith("?"):
        return "status"
    return None


def names_pc(text: str) -> bool:
    return bool(_PC.search(text or ""))


def _name(state: dict) -> str:
    name = (state.get("attributes") or {}).get("friendly_name")
    return str(name) if name else str(state.get("entity_id", "")).split(".", 1)[-1].replace("_", " ")


def find_switch(states: list[dict], configured: str) -> dict | None:
    """``[home] pc`` if set, else the one switch whose name says PC/computer."""
    if configured:
        return next((s for s in states if s.get("entity_id") == configured), None)
    for s in states:
        eid = str(s.get("entity_id", ""))
        if not eid.startswith("switch."):
            continue
        words = f"{eid.split('.', 1)[1]} {_name(s)}".lower().replace("_", " ")
        if _PC_SWITCH.search(words):
            return s
    return None


def restart_script(switch: str, name: str) -> dict:
    """The Home Assistant script that restarts the PC: off, wait until it is
    down (its state follows the network), half a minute more for the power to
    go, then on again."""
    return {
        "alias": f"Restart {name}",
        "description": "Written by JARVIS's pc skill: off, wait until it is down, on again.",
        "mode": "single",
        "sequence": [
            {"action": "switch.turn_off", "target": {"entity_id": switch}},
            {"wait_template": "{{ is_state('%s', 'off') }}" % switch,
             "timeout": "00:05:00", "continue_on_timeout": False},
            {"delay": {"seconds": 30}},
            {"action": "switch.turn_on", "target": {"entity_id": switch}},
        ],
    }


def _session():
    return requests.Session()


class _Refused(Exception):
    pass


def _post(http, url, headers, body):
    r = http.post(url, headers=headers, json=body, timeout=_TIMEOUT)
    if r.status_code in (401, 403):
        raise _Refused()
    r.raise_for_status()


def run(ctx, command: str = "", **_params) -> str:
    if not names_pc(command):
        return "I only switch your PC when you name it, sir."
    if _LEARNING.match(command or ""):
        return ("That sounds like something to learn rather than do, sir: "
                "say \"ask Edith to learn how to …\", or tell me plainly to turn it off, on or restart it.")
    want = wanted(command)
    if want is None:
        return "Off, on, or restart your PC, sir?"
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
        switch = find_switch(states, ctx.config.home.pc)
        if switch is None:
            return "Home Assistant has no switch for your PC, sir."
        eid, name, state = switch["entity_id"], _name(switch), switch.get("state")
        if state not in ("on", "off"):
            return f"Home Assistant can't reach the {name}, sir."
        if want == "status":
            return f"The {name} is {state}, sir."
        if want == "off":
            if state == "off":
                return f"The {name} is already off, sir."
            _post(http, f"{url}/api/services/switch/turn_off", headers, {"entity_id": eid})
            return f"I'm shutting down the {name}, sir."
        if want == "on" or state == "off":
            if want == "on" and state == "on":
                return f"The {name} is already on, sir."
            _post(http, f"{url}/api/services/switch/turn_on", headers, {"entity_id": eid})
            if want == "restart":
                return f"The {name} was off, sir, so I've turned it on."
            return f"I'm turning on the {name}, sir. Give it a minute to boot."
        script = "script.restart_" + eid.split(".", 1)[1]
        if not any(s.get("entity_id") == script for s in states):
            _post(http, f"{url}/api/config/script/config/{script.split('.', 1)[1]}", headers,
                  restart_script(eid, name))
            log.info("pc: wrote %s in Home Assistant", script)
        _post(http, f"{url}/api/services/script/turn_on", headers, {"entity_id": script})
    except _Refused:
        return "Home Assistant refused me, sir."
    except requests.RequestException as exc:
        log.warning("pc: Home Assistant failed (%s)", type(exc).__name__)
        return "I can't reach Home Assistant, sir."
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        log.warning("pc: Home Assistant answered oddly (%s)", type(exc).__name__)
        return "Home Assistant gave me an answer I can't read, sir."
    return f"I'm restarting the {name}, sir. It should be back in a minute or two."
