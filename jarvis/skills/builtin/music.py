"""The music in the house, paused or resumed, through Home Assistant.

Asked as "turn off the music" (2026-12-20, on the Voice PE, three times not
understood) or "resume the music": the skill reads Home Assistant's states
and pauses every music player that is playing, or plays every one that is
paused, in one ``media_player.media_pause`` / ``media_play`` call. Paused,
not stopped, so the queue is still there to resume.

A music player is one Music Assistant runs (its ``mass_player_type``
attribute, the Nest and the Voice PE here) or one whose current media is
music: "turn off the music" must not pause a film on the TV.

Like ``lights``, it uses ``[home] url`` and ``HA_TOKEN``; the token never
appears in a log line. Stop or resume is read from the sentence (the slot is
the whole utterance). Neither: it asks.
"""

from __future__ import annotations

import logging
import re

import requests

from jarvis.skills.contract import SkillManifest

log = logging.getLogger(__name__)

_TIMEOUT = 8

MANIFEST = SkillManifest(
    name="music",
    description="Pause the music playing in the house, or resume it.",
    examples=[
        "turn off the music",
        "turn the music off",
        "stop the music",
        "pause the music",
        "stop playing music",
        "kill the music",
        "turn off the music on the speaker",
        "turn off the music on my home assistant",
        "can you stop the music",
        "music off",
        "resume the music",
        "turn the music back on",
        "unpause the music",
        "continue playing the music",
        "music back on",
    ],
    params={"command": {"type": "string", "required": False}},
    permissions=frozenset({"net"}),
    voice="jarvis",
)

_RESUME = re.compile(r"\b(resume|unpause|continue|back\s+on)\b", re.IGNORECASE)
_STOP = re.compile(r"\b(off|stop|pause|kill|silence|enough)\b", re.IGNORECASE)
_ON = re.compile(r"\bon\b", re.IGNORECASE)


def wanted(text: str) -> str | None:
    """"stop", "resume", or None when the sentence says neither."""
    text = text or ""
    if _RESUME.search(text):
        return "resume"
    if _STOP.search(text):
        return "stop"
    if _ON.search(text):
        return "resume"
    return None


def is_music(state: dict) -> bool:
    attributes = state.get("attributes") or {}
    return bool(attributes.get("mass_player_type")) or attributes.get("media_content_type") == "music"


def _session():
    return requests.Session()


def run(ctx, command: str = "", **_params) -> str:
    want = wanted(command)
    if want is None:
        return "Shall I pause the music or resume it, sir?"
    url = (ctx.config.home.url or "").rstrip("/")
    token = ctx.config.ha_token
    if not url or not token:
        return "I have no Home Assistant to reach from here, sir."

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    now, service = ("playing", "media_pause") if want == "stop" else ("paused", "media_play")
    http = _session()
    try:
        r = http.get(f"{url}/api/states", headers=headers, timeout=_TIMEOUT)
        if r.status_code in (401, 403):
            return "Home Assistant refused me, sir."
        r.raise_for_status()
        targets = [
            s["entity_id"] for s in r.json()
            if str(s.get("entity_id", "")).startswith("media_player.")
            and s.get("state") == now and is_music(s)
        ]
        if not targets:
            return ("There is no music playing, sir." if want == "stop"
                    else "There is nothing paused to resume, sir.")
        r = http.post(f"{url}/api/services/media_player/{service}", headers=headers,
                      json={"entity_id": targets}, timeout=_TIMEOUT)
        if r.status_code in (401, 403):
            return "Home Assistant refused me, sir."
        r.raise_for_status()
    except requests.RequestException as exc:
        log.warning("music: Home Assistant failed (%s)", type(exc).__name__)
        return "I can't reach Home Assistant, sir."
    except (ValueError, TypeError, KeyError) as exc:
        log.warning("music: Home Assistant answered oddly (%s)", type(exc).__name__)
        return "Home Assistant gave me an answer I can't read, sir."
    return "The music is paused, sir." if want == "stop" else "Resuming the music, sir."
