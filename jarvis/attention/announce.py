"""Saying it: JARVIS's own voice on the Nest Mini, and the watch.

The line is rendered by the voder (Piper, the persona's voice) into a short
WAV under ``data/attention/audio/`` with an unguessable name. Music
Assistant's ``play_announcement`` fetches it from the hooks listener (through
jarvis-lb's NodePort) and plays it on the speaker: the music is paused, the
line is said, the music resumes. Both brains share ``data/``, so whichever
brain jarvis-lb picks can serve the file.

If Home Assistant or the voder is not there, the line goes to the watch as a
notification instead; nothing is lost silently.

M11 part D: **where**. ``rooms`` (the brain's ``RemoteServer``) knows the room
the owner is in: the last one spoken to. An announcement is said there: on
that room's speaker if ``room_speakers`` names one (the living room: the
Nest, which sounds better and pauses the music), otherwise on the room's own
edge. Then that room's edge listens a few seconds without the wake word, so
"explain it" just works. No room known: the default speaker, as M9 did. The
motorcycle alarm (``everywhere``) goes to the default speaker, every room
and the watch.

M10 part D: a speaker may be an **Assist satellite** (the Voice PE, room
``voice-pe``, in the bedroom). It gets the same WAV URL, through
``assist_satellite.start_conversation``: said, and then the Voice PE listens
without the wake word, so the answer comes back as a ``/converse`` turn. The
motorcycle alarm, which nobody is asked to answer, is
``assist_satellite.announce``. ``say_in`` says what JARVIS said in a room
after that room's turn was over (known issue #24) on the room's own speaker.
"""

from __future__ import annotations

import asyncio
import io
import logging
import secrets
import time
import wave
from pathlib import Path

log = logging.getLogger(__name__)

#: announcement files are deleted after this long: long enough for a slow fetch
KEEP_AUDIO_S = 15 * 60
#: M10 part D: an entity of this domain is a voice satellite (the Voice PE)
SATELLITE = "assist_satellite."


def is_satellite(entity: str) -> bool:
    return entity.startswith(SATELLITE)


#: a satellite in one of these states heard its wake word and is taking a request
AWAKE = ("listening", "processing")


def satellite_probe(ha, room_speakers: dict[str, str]):
    """``() -> bool``: is a voice satellite awake now (it heard "Hey Jarvis")?
    The brain asks it when the laptop's wake word fires, so that the Voice
    PE beside it answers instead (2026-12-19). None: no satellite, or no Home
    Assistant to ask."""
    satellites = [e for e in room_speakers.values() if is_satellite(e)]
    if ha is None or not satellites:
        return None
    return lambda: any(ha.state(e) in AWAKE for e in satellites)


def wav_bytes(pcm, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.astype("<i2").tobytes())
    return buf.getvalue()


class Announcer:
    #: Home Assistant answers play_announcement only once the line has played
    #: (music paused, line said, music resumed); the 8 s default call timeout
    #: turned every announcement into a "failure" (2026-12-13)
    PLAY_TIMEOUT_S = 90.0

    def __init__(self, *, ha=None, voder=None, audio_dir: Path, public_url: str = "",
                 speaker_entity: str = "", volume: int = 60, notify=None, rooms=None,
                 room_speakers: dict[str, str] | None = None) -> None:
        self.ha = ha
        self.voder = voder
        self.audio_dir = Path(audio_dir)
        self.public_url = public_url.rstrip("/")
        self.speaker_entity = speaker_entity
        self.volume = volume
        #: ``async (text) -> status``: the watch (``RemoteServer.notify``)
        self.notify = notify
        #: M11 part D: ``owner_room()``, ``rooms()``, ``announce_in``,
        #: ``listen_in`` (``RemoteServer``); None = no rooms, M9's behaviour
        self.rooms = rooms
        #: a room (edge device id) -> the speaker in that room
        self.room_speakers = dict(room_speakers or {})
        #: ``(text) -> None``, told each announcement that was said somewhere:
        #: the orchestrator's ``note_announced``, so "repeat that" can say it
        self.on_said = None

    @property
    def can_speak(self) -> bool:
        return self._can_play(self.speaker_entity)

    def _can_play(self, entity: str) -> bool:
        return bool(self.ha is not None and self.voder is not None and self.public_url and entity)

    def _cleanup(self) -> None:
        cutoff = time.time() - KEEP_AUDIO_S
        for path in self.audio_dir.glob("*.wav"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                pass

    def _render(self, text: str) -> str | None:
        """The file name of the rendered line, or None."""
        out = self.voder.speak_or_none(text)
        if out is None:
            return None
        pcm, rate = out
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup()
        name = secrets.token_urlsafe(24) + ".wav"
        (self.audio_dir / name).write_bytes(wav_bytes(pcm, rate))
        return name

    def _play(self, name: str, entity: str, text: str = "", listen: bool = False) -> None:
        url = f"{self.public_url}/announce/{name}"
        if is_satellite(entity):
            # Home Assistant fetches the URL itself and streams it to the
            # satellite; the text is only what it shows. start_conversation
            # then runs the satellite's pipeline from the microphone, without
            # the wake word: its answer is a /converse turn.
            if listen:
                service, data = "start_conversation", {"start_media_id": url, "start_message": text}
            else:
                service, data = "announce", {"media_id": url, "message": text}
            self.ha.call("assist_satellite", service, {"entity_id": entity, **data},
                         timeout_s=self.PLAY_TIMEOUT_S)
            return
        self.ha.call("music_assistant", "play_announcement", {
            "entity_id": entity,
            "url": url,
            "announce_volume": self.volume,
        }, timeout_s=self.PLAY_TIMEOUT_S)

    async def _on_speaker(self, text: str, entity: str, *, listen: bool = False) -> bool:
        if not self._can_play(entity):
            return False
        try:
            name = await asyncio.to_thread(self._render, text)
            if name is None:
                return False
            await asyncio.to_thread(self._play, name, entity, text, listen)
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("announcement on %s failed (%s)", entity, type(exc).__name__)
            return False

    async def _in_room(self, room: str, text: str) -> bool:
        try:
            return bool(await self.rooms.announce_in(room, text))
        except Exception as exc:  # noqa: BLE001
            log.warning("announcement in %s failed: %s", room, exc)
            return False

    async def say(self, text: str, *, watch: bool = False, everywhere: bool = False) -> list[str]:
        """Where it was said: "nest" (a speaker), a room's device id, "watch"."""
        where: list[str] = []
        if everywhere:
            await self._everywhere(text, where)
        else:
            await self._where_you_are(text, where)
        if (watch or not where) and self.notify is not None:
            try:
                status = await self.notify(text)
                if status in ("sent", "queued"):
                    where.append("watch")
            except Exception as exc:  # noqa: BLE001
                log.warning("notify failed: %s", exc)
        log.info("attention: said %r on %s", text[:80], ", ".join(where) or "nothing")
        if where and self.on_said is not None:
            try:
                self.on_said(text)
            except Exception as exc:  # noqa: BLE001 — never a reason to fail the announcement
                log.warning("could not note the announcement: %s", exc)
        return where

    async def _where_you_are(self, text: str, where: list[str]) -> None:
        room = self.rooms.owner_room() if self.rooms is not None else None
        entity = self.room_speakers.get(room) if room else None
        if room and not entity:
            if await self._in_room(room, text):
                where.append(room)
                return
            room = None  # it could not take it: the default speaker, nobody listens
        if room:
            self._speaking_in(room, text)
        entity = entity or self.speaker_entity
        if is_satellite(entity):
            # it listens for the answer itself
            if await self._on_speaker(text, entity, listen=True):
                where.append(room or entity)
            return
        if await self._on_speaker(text, entity):
            where.append("nest")
            if room:
                try:
                    await self.rooms.listen_in(room)
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not open %s for the answer: %s", room, exc)

    def _speaking_in(self, room: str, text: str) -> None:
        """Tell the room its speaker is about to say this, so that its mic
        hearing it is not taken for an answer."""
        try:
            self.rooms.speaking_in(room, text)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not tell %s what is being said: %s", room, exc)

    async def _everywhere(self, text: str, where: list[str]) -> None:
        """The motorcycle: every speaker once, every room without one."""
        if self.rooms is not None:
            for room in self.rooms.rooms():
                if room in self.room_speakers:
                    self._speaking_in(room, text)
        speakers = [self.speaker_entity, *self.room_speakers.values()]
        rooms_of = {e: r for r, e in self.room_speakers.items()}
        for entity in dict.fromkeys(e for e in speakers if e):
            if not await self._on_speaker(text, entity):
                continue
            label = rooms_of.get(entity, entity) if is_satellite(entity) else "nest"
            if label not in where:
                where.append(label)
        if self.rooms is None:
            return
        for room in self.rooms.rooms():
            if room not in self.room_speakers and await self._in_room(room, text):
                where.append(room)

    async def say_in(self, room: str, text: str) -> list[str]:
        """What JARVIS said in ``room`` after that room's turn was over (the
        Voice PE's ``/converse`` answer had gone back: known issue #24). On
        the room's own speaker; a question with the satellite listening, so it
        can be answered. A room with no speaker of its own: where you are."""
        entity = self.room_speakers.get(room, "")
        if not entity:
            return await self.say(text)
        listen = is_satellite(entity) and text.rstrip().endswith("?")
        if await self._on_speaker(text, entity, listen=listen):
            where = [room if is_satellite(entity) else "nest"]
            log.info("attention: said %r late in %s", text[:80], room)
            return where
        return await self.say(text)
