"""Saying it: JARVIS's own voice on the Nest Mini, and the watch.

The line is rendered by the voder (Piper, the persona's voice) into a short
WAV under ``data/attention/audio/`` with an unguessable name. Music
Assistant's ``play_announcement`` fetches it from the hooks listener (through
jarvis-lb's NodePort) and plays it on the speaker: the music is paused, the
line is said, the music resumes. Both brains share ``data/``, so whichever
brain jarvis-lb picks can serve the file.

If Home Assistant or the voder is not there, the line goes to the watch as a
notification instead; nothing is lost silently.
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
                 speaker_entity: str = "", volume: int = 60, notify=None) -> None:
        self.ha = ha
        self.voder = voder
        self.audio_dir = Path(audio_dir)
        self.public_url = public_url.rstrip("/")
        self.speaker_entity = speaker_entity
        self.volume = volume
        #: ``async (text) -> status``: the watch (``RemoteServer.notify``)
        self.notify = notify

    @property
    def can_speak(self) -> bool:
        return bool(self.ha is not None and self.voder is not None and self.public_url
                    and self.speaker_entity)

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

    def _play(self, name: str) -> None:
        self.ha.call("music_assistant", "play_announcement", {
            "entity_id": self.speaker_entity,
            "url": f"{self.public_url}/announce/{name}",
            "announce_volume": self.volume,
        }, timeout_s=self.PLAY_TIMEOUT_S)

    async def say(self, text: str, *, watch: bool = False) -> list[str]:
        """Where it was said: "nest", "watch", both, or neither."""
        where: list[str] = []
        if self.can_speak:
            try:
                name = await asyncio.to_thread(self._render, text)
                if name is not None:
                    await asyncio.to_thread(self._play, name)
                    where.append("nest")
            except Exception as exc:  # noqa: BLE001
                log.warning("announcement on the speaker failed (%s); the watch instead", type(exc).__name__)
        if (watch or not where) and self.notify is not None:
            try:
                status = await self.notify(text)
                if status in ("sent", "queued"):
                    where.append("watch")
            except Exception as exc:  # noqa: BLE001
                log.warning("notify failed: %s", exc)
        log.info("attention: said %r on %s", text[:80], ", ".join(where) or "nothing")
        return where
