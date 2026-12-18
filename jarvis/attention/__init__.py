"""M9: JARVIS speaks first — the attention loop.

PRD/milestone-9-screen-and-security-news.md, stage 1. Things worth saying
come from the alarm-stack (Alertmanager's webhook, ``hooks.py``) and from
cybernews (polled, ``sources.py``). Each one is decided by a table in code
(``policy.decide``): said now, held for the next break, kept for the welcome
back, or only in the digest. Nothing is said unless the owner's phone is on
the home WiFi (``home.Presence``), and nothing is said twice
(``store.AttentionStore``, shared by both brains).

"The next break", before the screen agent exists (stage 2): the end of a
conversation with JARVIS, a TV or speaker that stops playing, the phone's
do-not-disturb turning off, the end of quiet hours, or ``max_hold`` at the
latest.

Skills reach it as ``ctx.attention``: ``news_digest``, ``alert_digest``,
``quiet``, ``resume``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
from dataclasses import dataclass

from jarvis.attention.lines import and_list, combine, lower_first, sentence, welcome_back
from jarvis.attention.policy import Item, Situation, decide
from jarvis.attention.sources import item_from_story, items_from_alertmanager
from jarvis.attention.store import AttentionStore

log = logging.getLogger(__name__)

__all__ = ["Attention", "AttentionSettings", "build_attention"]

#: how far back a news poll looks; read and escalated flags change within it
NEWS_WINDOW_S = 48 * 3600.0
_NOT_PLAYING = ("idle", "paused", "off", "standby", "unavailable", "unknown")
#: M10 part D: an Assist satellite (the Voice PE) in one of these states is in
#: a conversation; back to anything else, the conversation is over
_SATELLITE_TALKING = ("listening", "processing", "responding")
#: M11 part D: "explain it" / "silence it" are about what was said this recently
FOLLOW_UP_WINDOW_S = 15 * 60.0
#: and "silence it" keeps that alert or product to itself for this long
SILENCE_S = 24 * 3600.0
_NOTHING_LATELY = "I haven't announced anything in the last quarter of an hour, sir."


@dataclass
class AttentionSettings:
    presence_entity: str = ""
    ssid_prefix: str = "Navanda"
    away_grace_s: float = 120.0
    dnd_entity: str = ""
    media_players: tuple[str, ...] = ()
    max_hold_s: float = 30 * 60.0
    max_interrupts_per_hour: int = 2
    quiet_start: str = "23:00"
    quiet_end: str = "07:00"
    timezone: str = ""
    welcome_delay_s: float = 60.0
    news_interval_s: float = 120.0
    lease_s: float = 30.0
    poll_s: float = 0.0        # Home Assistant polled every tick when 0
    #: M10 part D: the voice satellites among the speakers (the Voice PE)
    satellites: tuple[str, ...] = ()

    @classmethod
    def from_config(cls, config) -> "AttentionSettings":
        a, h = config.attention, config.home
        return cls(
            presence_entity=h.presence_entity, ssid_prefix=h.ssid_prefix, away_grace_s=h.away_grace_s,
            dnd_entity=h.dnd_entity, media_players=h.media_players, max_hold_s=a.max_hold_min * 60.0,
            max_interrupts_per_hour=a.max_interrupts_per_hour, quiet_start=a.quiet_start,
            quiet_end=a.quiet_end, timezone=config.general.timezone,
            welcome_delay_s=a.welcome_delay_s, news_interval_s=a.news_interval_s, poll_s=h.poll_s,
            satellites=_satellites(h.speaker, *h.room_speakers.values()),
        )


def _satellites(*entities: str) -> tuple[str, ...]:
    from jarvis.attention.announce import is_satellite

    return tuple(dict.fromkeys(e for e in entities if e and is_satellite(e)))


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


class Attention:
    def __init__(self, settings: AttentionSettings, *, store: AttentionStore, home=None, feed=None,
                 speaker=None, holder: str = "brain", priority: int = 0, clock=time.time,
                 busy=lambda: False) -> None:
        from jarvis.attention.home import Presence

        self.settings = settings
        self.store = store
        self.home = home
        self.feed = feed
        self.speaker = speaker
        self.holder = holder
        self.priority = priority
        self.clock = clock
        #: a conversation with JARVIS is going on
        self.busy = busy
        self.presence = Presence(settings.ssid_prefix, settings.away_grace_s)
        self._break = False
        self._dnd: bool | None = None
        self._playing: set[str] = set()
        #: M10 part D: satellites in a conversation right now
        self._talking: set[str] = set()
        self._was_quiet = False
        self._welcome_at: float | None = None
        self._next_news = 0.0
        self._next_poll = 0.0
        self.leader = False

    # -- in: from either brain ----------------------------------------------

    def receive_alerts(self, payload: dict) -> None:
        """An Alertmanager webhook body (the hooks listener). Into the shared
        inbox: whichever brain holds the lease decides."""
        items = items_from_alertmanager(payload, now=self.clock())
        self.store.add_inbox([i.to_json() for i in items])

    def session_ended(self) -> None:
        """A conversation with JARVIS just ended: a good moment."""
        self._break = True

    # -- what the skills ask -------------------------------------------------

    def quiet(self, minutes: float) -> str:
        with self.store.update() as state:
            state["quiet_until"] = self.clock() + minutes * 60.0
        return f"Very good, sir. I'll keep anything but the motorcycle to myself for {_duration(minutes)}."

    def resume(self) -> str:
        with self.store.update() as state:
            state["quiet_until"] = 0.0
        self._break = True
        return "Very good, sir. I'll speak up again when something matters."

    def alert_digest(self) -> str:
        firing = list(self.store.read()["firing"].values())
        if not firing:
            return "No alerts are firing, sir."
        titles = [lower_first(f["title"]) for f in firing]
        if len(titles) == 1:
            return f"One alert is firing, sir: {titles[0]}."
        return f"{len(titles)} alerts are firing, sir: {and_list(titles[:5])}."

    # -- the follow-up (M11 part D) ------------------------------------------

    def _last_said(self) -> list[Item]:
        last = self.store.read().get("last_said") or {}
        if not last or self.clock() - float(last.get("at") or 0.0) > FOLLOW_UP_WINDOW_S:
            return []
        return [Item.from_json(d) for d in last.get("items") or []]

    def explain_last(self) -> str:
        """"Explain it": more about what was just announced. From what the
        source said (the alert's description, cybernews's summary); nothing
        is made up, and Claude is not asked."""
        items = self._last_said()
        if not items:
            return _NOTHING_LATELY
        lines = []
        for item in items[:3]:
            what = _stop(lower_first(item.title))
            if item.detail:
                lines.append(f"Sir, {what} {sentence(item.detail)}")
            elif item.kind == "news":
                lines.append(f"Cybernews has nothing beyond the headline, sir: {what}")
            else:
                lines.append(f"That is all the alert says, sir: {what}")
        return " ".join(lines)

    def silence_last(self) -> str:
        """"Silence it": what was just announced is not said again for a day
        (it still goes to the digest). Never the motorcycle alarm."""
        items = self._last_said()
        if not items:
            return _NOTHING_LATELY
        bike = [i for i in items if i.level == "bike"]
        rest = [i for i in items if i.level != "bike" and i.topic]
        if rest:
            until = self.clock() + SILENCE_S
            with self.store.update() as state:
                for item in rest:
                    state["muted"][item.topic] = until
        if not rest:
            return "I'm afraid I can't silence the motorcycle alarm, sir."
        titles = "; ".join(lower_first(i.title) for i in rest)
        line = f"Very good, sir. Silenced until tomorrow: {_stop(titles)}"
        if bike:
            line += " The motorcycle alarm, I'm afraid, I can't silence."
        return line

    def news_digest(self) -> str:
        news = [Item.from_json(d) for d in self.store.read()["digest"] if d.get("kind") == "news"]
        if not news:
            return "Nothing new in the security news in the last two days, sir."
        mine = [i for i in news if i.servers]
        line = f"{len(news)} security {'story' if len(news) == 1 else 'stories'} in the last two days, sir"
        if mine:
            line += f", {len(mine)} about your servers: " + "; ".join(lower_first(i.title) for i in mine[:3])
        else:
            line += ". The latest: " + lower_first(news[-1].title)
        return line + "."

    # -- the loop --------------------------------------------------------------

    async def run(self, tick_s: float = 5.0) -> None:
        try:
            while True:
                try:
                    await self.tick()
                except Exception:  # noqa: BLE001
                    log.exception("attention tick failed")
                await asyncio.sleep(tick_s)
        finally:
            if self.leader:
                await asyncio.to_thread(self.store.release_lease, self.holder)

    async def tick(self) -> None:
        now = self.clock()
        self.leader = await asyncio.to_thread(
            self.store.take_lease, self.holder, self.priority, now=now, ttl=self.settings.lease_s
        )
        if not self.leader:
            return
        await self._poll_home(now)
        stories = await self._poll_news(now)
        said = await asyncio.to_thread(self._decide, now, stories)
        for text, watch, interrupt, items, everywhere in said:
            where = []
            if self.speaker is not None:
                where = await self.speaker.say(text, watch=watch, everywhere=everywhere)
            with self.store.update() as state:
                if interrupt:
                    state["interrupts"].append(now)
                if where:
                    # what "explain it" and "silence it" are about
                    state["last_said"] = {"at": self.clock(), "items": [i.to_json() for i in items]}

    async def _poll_home(self, now: float) -> None:
        s = self.settings
        if self.home is None or now < self._next_poll:
            return
        self._next_poll = now + s.poll_s
        get = self.home.state
        ssid = await asyncio.to_thread(get, s.presence_entity) if s.presence_entity else None
        before = self.presence.state
        after = self.presence.update(ssid, now)
        if before == "away" and after == "home":
            self._welcome_at = now + s.welcome_delay_s
        if s.dnd_entity:
            dnd = await asyncio.to_thread(get, s.dnd_entity)
            if dnd is not None:
                on = dnd != "off"
                if self._dnd and not on:
                    self._break = True
                self._dnd = on
        for player in s.media_players:
            state = await asyncio.to_thread(get, player)
            if state is None:
                continue
            if state == "playing":
                self._playing.add(player)
            elif player in self._playing and state in _NOT_PLAYING:
                self._playing.discard(player)
                self._break = True
        for satellite in s.satellites:
            state = await asyncio.to_thread(get, satellite)
            if state is None:
                continue            # unreadable: no change
            if state in _SATELLITE_TALKING:
                self._talking.add(satellite)
            elif satellite in self._talking:
                self._talking.discard(satellite)
                self._break = True  # a Voice PE conversation just ended

    async def _poll_news(self, now: float) -> list[dict] | None:
        if self.feed is None or now < self._next_news:
            return None
        self._next_news = now + self.settings.news_interval_s
        return await asyncio.to_thread(self.feed.fetch, now - NEWS_WINDOW_S)

    def _quiet_hours(self, now: float) -> bool:
        s = self.settings
        start, end = _minutes(s.quiet_start), _minutes(s.quiet_end)
        if start == end:
            return False
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(s.timezone) if s.timezone else None
        local = dt.datetime.fromtimestamp(now, tz)
        m = local.hour * 60 + local.minute
        return start <= m < end if start < end else (m >= start or m < end)

    def _decide(self, now: float, stories: list[dict] | None) -> list[tuple]:
        """Everything that needs the shared state, under its lock. Returns
        what to say: (text, also on the watch, counts as an interruption, the
        items it is about, in every room)."""
        s = self.settings
        out: list[tuple] = []
        with self.store.update() as state:
            AttentionStore.prune(state, now)
            quiet_hours = self._quiet_hours(now)
            quiet = quiet_hours or now < float(state.get("quiet_until") or 0.0)
            if self._was_quiet and not quiet:
                self._break = True            # quiet hours just ended
            self._was_quiet = quiet
            home = self.presence.state == "home"
            sit = Situation(
                home=home, dnd=bool(self._dnd), quiet=quiet, in_session=bool(self.busy()) or bool(self._talking),
                interrupts_last_hour=len(state["interrupts"]), max_interrupts=s.max_interrupts_per_hour,
            )
            incoming = [Item.from_json(d) for d in state["inbox"]]
            state["inbox"] = []
            incoming += self._news_items(state, stories, now)
            self._refresh_read(state, stories)

            now_items: list[Item] = []
            for item in incoming:
                if item.key in state["announced"] or any(p["key"] == item.key for p in state["pending"]):
                    continue
                if item.kind == "resolved":
                    self._resolve(state, item, home)
                    continue
                if item.kind == "alert":
                    state["firing"][item.ref] = item.to_json()
                choice = decide(item, sit)
                if item.level != "bike" and item.topic in state["muted"] and choice != "drop":
                    choice = "digest"    # "silence it" (M11 part D)
                if item.kind == "news" or choice == "digest":
                    state["digest"].append(item.to_json())
                if choice == "now":
                    now_items.append(item)
                elif choice == "hold":
                    state["pending"].append(item.to_json())
                elif choice == "away":
                    state["away"].append(item.to_json())
                if choice in ("digest", "drop"):
                    state["announced"][item.key] = now

            if now_items:
                bike = [i for i in now_items if i.level == "bike"]
                rest = [i for i in now_items if i.level != "bike"]
                for group, interrupt in ((bike, False), (rest, True)):
                    if group:
                        out.append((combine(group), True, interrupt, group, group is bike))
                        for i in group:
                            state["announced"][i.key] = now

            # away: what was held goes to the welcome back instead
            if not home and state["pending"]:
                state["away"].extend(state["pending"])
                state["pending"] = []

            # the welcome back
            if home and self._welcome_at is not None and now >= self._welcome_at and not sit.in_session:
                self._welcome_at = None
                log_items = [Item.from_json(d) for d in state["away"]]
                state["away"] = []
                firing_keys = {f["key"] for f in state["firing"].values()}
                text = welcome_back(log_items, firing_keys)
                if text:
                    out.append((text, False, False, log_items, False))
                for i in log_items:
                    state["announced"][i.key] = now
            elif home and self._welcome_at is None and state["away"]:
                self._welcome_at = now + s.welcome_delay_s   # came home before the brain knew

            # held items: at a break, or when they have waited long enough
            pending = [Item.from_json(d) for d in state["pending"] if not d.get("read")]
            state["pending"] = [p.to_json() for p in pending]
            free = home and not quiet and not sit.dnd and not sit.in_session
            overdue = any(now - p.created >= s.max_hold_s for p in pending)
            if pending and free and (self._break or overdue):
                out.append((combine(pending), False, False, pending, False))
                for p in pending:
                    state["announced"][p.key] = now
                state["pending"] = []
            if free:
                self._break = False
        return out

    def _resolve(self, state: dict, item: Item, home: bool) -> None:
        """A firing is over. Said (at a break) only if its firing was said; a
        firing still held or kept for the welcome back is simply dropped."""
        fingerprint = item.ref.split(":")[1] if item.ref.count(":") >= 2 else ""
        state["firing"].pop(fingerprint, None)
        held = [p for p in state["pending"] if p["key"] == item.ref]
        if held:
            state["pending"] = [p for p in state["pending"] if p["key"] != item.ref]
            state["announced"][item.ref] = self.clock()
        state["announced"][item.key] = self.clock()
        if item.ref in state["announced"] and not held and not any(a["key"] == item.ref for a in state["away"]):
            if home:
                state["pending"].append(item.to_json())
                state["announced"].pop(item.key, None)

    def _news_items(self, state: dict, stories: list[dict] | None, now: float) -> list[Item]:
        if stories is None:
            return []
        if state.get("news_cursor") is None:
            # first start: what is already there was pushed to the phone long
            # ago; reading two days of it aloud would be the opposite of useful
            for s in stories:
                state["announced"][item_from_story(s, now=now).key] = now
            state["news_cursor"] = now
            return []
        state["news_cursor"] = now
        return [item_from_story(s, now=now) for s in stories]

    @staticmethod
    def _refresh_read(state: dict, stories: list[dict] | None) -> None:
        """A story opened in cybernews since it was held is not said."""
        if not stories:
            return
        read = {str(s.get("id")) for s in stories if s.get("read_at")}
        for p in state["pending"] + state["away"]:
            if p.get("kind") == "news" and p.get("ref") in read:
                p["read"] = True
        state["away"] = [p for p in state["away"] if not p.get("read")]


def _stop(text: str) -> str:
    """A full stop at the end, the first letter left as it is."""
    text = " ".join(str(text).split())
    return text if not text or text[-1] in ".!?" else text + "."


def _duration(minutes: float) -> str:
    minutes = int(round(minutes))
    if minutes % 60 == 0:
        hours = minutes // 60
        return "an hour" if hours == 1 else f"{hours} hours"
    return f"{minutes} minutes"


def build_attention(config, *, voder=None, notify=None, busy=lambda: False, rooms=None,
                    converse=None):
    """The loop, its speaker and its hooks listener, from config — or None
    when ``[attention] enabled`` is off. ``(attention, hooks)``. ``converse``
    (M10): ``RemoteServer.converse``, served as POST /converse on the same
    listener when JARVIS_CONVERSE_TOKEN is set."""
    import socket

    from jarvis.attention.announce import Announcer
    from jarvis.attention.home import HomeAssistant
    from jarvis.attention.hooks import Hooks
    from jarvis.attention.sources import CybernewsFeed

    if not config.attention.enabled:
        return None, None
    directory = config.data_dir / "attention"
    home = None
    if config.home.url and config.ha_token:
        home = HomeAssistant(config.home.url, config.ha_token)
    elif config.home.url:
        log.warning("[home] url is set but HA_TOKEN is not: nobody is known to be home")
    speaker = Announcer(
        ha=home, voder=voder, audio_dir=directory / "audio", public_url=config.attention.public_url,
        speaker_entity=config.home.speaker, volume=config.home.announce_volume, notify=notify,
        rooms=rooms, room_speakers=config.home.room_speakers,
    )
    attention = Attention(
        AttentionSettings.from_config(config),
        store=AttentionStore(directory),
        home=home,
        feed=CybernewsFeed(config.attention.news_url) if config.attention.news_url else None,
        speaker=speaker,
        holder=f"{socket.gethostname()}:{config.attention.lease_priority}",
        priority=config.attention.lease_priority,
        busy=busy,
    )
    hooks = Hooks(token=config.hook_token, on_alerts=attention.receive_alerts,
                  audio_dir=directory / "audio", host=config.attention.hooks_host,
                  port=config.attention.hooks_port,
                  converse=converse, converse_token=config.converse_token)
    return attention, hooks
