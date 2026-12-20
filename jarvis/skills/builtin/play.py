"""Play music through Music Assistant (Home Assistant), in the room asked from.

2026-12-20, on the Voice PE: "Play my YouTube playlist called Gaming on
YouTube Music." answered "Playing … on YouTube, sir." and nothing played. The
skill, ported from ``actions/play.py``, opened a web browser: in the pod there
is none. Now:

- **What**: a playlist of the owner's own Music Assistant library first,
  matched loosely (Whisper hears "Gaming", the playlist is "Gameing"); else
  Music Assistant's search (YouTube Music behind it): an artist, playlist or
  album of that name, else the best track with radio mode, so more like it
  follows. "the album …", "playlist …", "songs by …" say which kind.
- **Where**: the player of the device asked from (``[home] music_players``),
  or of a room named in the sentence ("in the bedroom"), or every player
  ("everywhere", "on the whole system"); otherwise ``[home] speaker``.
- **Without Home Assistant** (a laptop on its own): a YouTube search in the
  browser, as before.

The token never appears in a log line or a spoken one: errors are logged by
type.
"""

from __future__ import annotations

import logging
import re
import urllib.parse
import webbrowser
from dataclasses import dataclass
from difflib import SequenceMatcher

import requests

from jarvis.skills.contract import SkillManifest

log = logging.getLogger(__name__)

_TIMEOUT = 8
#: a search goes out to YouTube Music, and is slower
_SEARCH_TIMEOUT = 20
#: how alike a spoken name and a playlist's must be ("gaming" / "Gameing": 0.92)
_ALIKE = 0.8
_EVERYWHERE = "everywhere"

MANIFEST = SkillManifest(
    name="play",
    description="Play music, a playlist, an artist or an album on the speakers.",
    examples=[
        "play lofi beats",
        "play some jazz",
        "put on the beatles",
        "play relaxing piano music",
        "play my gaming playlist",
        "play my playlist called rock",
        "play my youtube playlist called gaming on youtube music",
        "start the playlist on the whole system",
        "play the album abbey road",
        "play songs by queen everywhere",
        "play some music in the bedroom",
        "put on my baldurs gate playlist",
    ],
    params={"query": {"type": "string", "required": True}},
    permissions=frozenset({"net"}),
    voice="jarvis",
)


@dataclass(frozen=True)
class Asked:
    name: str
    #: "playlist", "album", "artist", "track", or None: any
    kind: str | None
    #: "everywhere", a room's name as configured, or None: where it was asked
    where: str | None


_EVERYWHERE_RE = re.compile(
    r"\b(?:(?:on|in|through(?:out)?)\s+)?(?:the\s+)?(?:whole|entire)\s+(?:system|house|home|flat|apartment)\b"
    r"|\b(?:on|in)\s+(?:all|every)\s+(?:the\s+)?(?:speakers?|rooms?)\b"
    r"|\beverywhere\b",
    re.IGNORECASE,
)
_SERVICE_RE = re.compile(
    r"\b(?:on|from|in|with)\s+(?:youtube(?:\s+music)?|spotify|music\s+assistant|(?:my\s+)?home\s+assist[a-z]*)\b",
    re.IGNORECASE,
)
_BARE_SERVICE_RE = re.compile(r"\byoutube(?:\s+music)?\b", re.IGNORECASE)
_LEAD_RE = re.compile(r"^(?:please\s+)?(?:start\s+playing|start|play|put\s+on|queue(?:\s+up)?)\s+",
                      re.IGNORECASE)
_TRAIL_RE = re.compile(r"\s+(?:please|now|for\s+me|jarvis)$", re.IGNORECASE)
_BY_RE = re.compile(r"\b(?:(?:some|the)\s+)?(?:songs?|music|tracks?)\s+(?:by|from)\s+", re.IGNORECASE)
_KIND_RE = re.compile(r"(?:\b(?:my|the|a)\s+)?\b(playlist|album|artist|song|track)\b(?:\s+(?:called|named))?",
                      re.IGNORECASE)
_LEADING_WORD_RE = re.compile(r"^(?:my|some|a)\s+", re.IGNORECASE)
_ARTICLE_RE = re.compile(r"^(?:the|my|a)\s+", re.IGNORECASE)
_NOTHING = {"", "the", "my", "a", "some", "it", "that", "one", "music", "something"}


def parse(text: str, rooms=()) -> Asked:
    """What is asked to be played, of which kind, and where."""
    t = re.sub(r"[.!?]+$", "", (text or "").strip())
    where = None
    if _EVERYWHERE_RE.search(t):
        where = _EVERYWHERE
        t = _EVERYWHERE_RE.sub(" ", t)
    else:
        for room in sorted(rooms, key=len, reverse=True):
            pattern = re.compile(r"\b(?:in|on)\s+(?:the\s+)?" + re.escape(room).replace(r"\ ", r"\s+")
                                 + r"(?:\s+speaker)?\b", re.IGNORECASE)
            if pattern.search(t):
                where = room
                t = pattern.sub(" ", t)
                break
    t = _SERVICE_RE.sub(" ", t)
    t = _BARE_SERVICE_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    t = _LEAD_RE.sub("", t)
    while _TRAIL_RE.search(t):
        t = _TRAIL_RE.sub("", t)
    kind = None
    if _BY_RE.search(t):
        kind = "artist"
        t = _BY_RE.sub(" ", t)
    elif (m := _KIND_RE.search(t)) is not None:
        kind = m.group(1).lower()
        kind = "track" if kind == "song" else kind
        t = t[:m.start()] + " " + t[m.end():]
    t = re.sub(r"\s+", " ", t).strip(" ,")
    t = _LEADING_WORD_RE.sub("", t)
    if t.lower() in _NOTHING:
        t = ""
    return Asked(t, kind, where)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _alike(spoken: str, name: str) -> float:
    target = _norm(name)
    return max(SequenceMatcher(None, _norm(s), target).ratio()
               for s in (spoken, _ARTICLE_RE.sub("", spoken)))


def _session():
    return requests.Session()


class _Refused(Exception):
    pass


class _HA:
    def __init__(self, url: str, token: str) -> None:
        self.url = url
        self.headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self.http = _session()

    def _check(self, r):
        if r.status_code in (401, 403):
            raise _Refused()
        r.raise_for_status()
        return r

    def entry(self) -> str | None:
        r = self._check(self.http.get(f"{self.url}/api/config/config_entries/entry",
                                      headers=self.headers, timeout=_TIMEOUT))
        return next((e["entry_id"] for e in r.json() if e.get("domain") == "music_assistant"), None)

    def ask(self, service: str, data: dict, timeout: float = _TIMEOUT) -> dict:
        r = self._check(self.http.post(f"{self.url}/api/services/music_assistant/{service}?return_response",
                                       headers=self.headers, json=data, timeout=timeout))
        return r.json().get("service_response") or {}

    def play(self, data: dict) -> None:
        self._check(self.http.post(f"{self.url}/api/services/music_assistant/play_media",
                                   headers=self.headers, json=data, timeout=_TIMEOUT))


def _targets(ctx, where: str | None) -> list[str]:
    home = ctx.config.home
    players = home.music_players
    default = home.speaker if home.speaker.startswith("media_player.") else ""
    if where == _EVERYWHERE:
        found = [*players.values(), default]
    elif where:
        found = [players.get(where, "")]
    else:
        device = getattr(ctx.memory, "device", None) or ""
        found = [players.get(device, "") or default]
    return list(dict.fromkeys(e for e in found if e))


def _pick(found: dict, asked: Asked) -> tuple[dict, str, bool] | None:
    """(item, its media type, radio mode) from a search's answer."""
    def first(kind):
        items = found.get(kind + "s") or []
        return items[0] if items else None

    if asked.kind:
        item = first(asked.kind)
        return (item, asked.kind, False) if item else None
    for kind in ("artist", "playlist", "album"):
        item = first(kind)
        if item and _alike(asked.name, item.get("name", "")) >= _ALIKE:
            return item, kind, False
    for kind, radio in (("track", True), ("playlist", False), ("album", False), ("artist", False)):
        item = first(kind)
        if item:
            return item, kind, radio
    return None


def _said(item: dict, kind: str, mine: bool) -> str:
    # "So What (Audio) (Official Audio)": the brackets are YouTube's, not the name
    name = re.sub(r"\s*[(\[][^)\]]*[)\]]", "", item.get("name", "")).strip() or item.get("name") or "it"
    if mine:
        return f"your {name} playlist"
    if kind == "track":
        artists = [a.get("name") for a in item.get("artists") or [] if a.get("name")]
        return f"{name} by {artists[0]}" if artists else name
    return name


def _youtube(query: str) -> str:
    url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(query)
    webbrowser.open(url)
    return f"Playing {query} on YouTube, sir."


def run(ctx, query: str = "", **_params) -> str:
    home = ctx.config.home
    url = (home.url or "").rstrip("/")
    token = ctx.config.ha_token
    if not url or not token:
        query = (query or "").strip()
        return _youtube(query) if query else "What would you like me to play, sir?"

    asked = parse(query, rooms=tuple(home.music_players))
    if not asked.name:
        return ("Which playlist would you like, sir?" if asked.kind == "playlist"
                else "What would you like me to play, sir?")
    targets = _targets(ctx, asked.where)
    if not targets:
        return "I have no speaker to play it on, sir."
    where = {None: "", _EVERYWHERE: " everywhere"}.get(asked.where, f" in the {asked.where}")

    try:
        ha = _HA(url, token)
        entry = ha.entry()
        if entry is None:
            return "Music Assistant isn't set up in Home Assistant, sir."
        pick = None
        if asked.kind in (None, "playlist"):
            library = ha.ask("get_library", {"config_entry_id": entry, "media_type": "playlist",
                                             "limit": 500}).get("items") or []
            scored = [(_alike(asked.name, p.get("name", "")), i, p) for i, p in enumerate(library)]
            best = max(scored, default=None, key=lambda s: (s[0], -s[1]))
            if best is not None and best[0] >= _ALIKE:
                pick = (best[2], "playlist", False, True)
        if pick is None:
            kinds = [asked.kind] if asked.kind else ["artist", "playlist", "album", "track"]
            found = ha.ask("search", {"config_entry_id": entry, "name": asked.name,
                                      "media_type": kinds, "limit": 5}, timeout=_SEARCH_TIMEOUT)
            chosen = _pick(found, asked)
            if chosen is None:
                return f"I couldn't find {asked.name}, sir."
            pick = (*chosen, False)
        item, kind, radio, mine = pick
        data = {"entity_id": targets, "media_id": item["uri"], "media_type": kind}
        if radio:
            data["radio_mode"] = True
        ha.play(data)
    except _Refused:
        return "Home Assistant refused me, sir."
    except requests.RequestException as exc:
        log.warning("play: Home Assistant failed (%s)", type(exc).__name__)
        return "I can't reach Home Assistant, sir."
    except (ValueError, TypeError, KeyError) as exc:
        log.warning("play: Home Assistant answered oddly (%s)", type(exc).__name__)
        return "Home Assistant gave me an answer I can't read, sir."
    return f"Playing {_said(item, kind, mine)}{where}, sir."
