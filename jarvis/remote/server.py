"""The brain's WebSocket server, and ``RemoteLink`` (M3 decisions 7, 9, 10).

``RemoteLink`` plays the orchestrator's ``wake``, ``mic``, ``stt`` and ``tts``
roles, exactly as ``TextIO`` plays ``mic`` and ``stt`` from queued text — **the
orchestrator is not rewritten**. By the time it sees anything, the segments have
been transcribed by ``jarvis-whisper``, gated by the addressing mode and merged
by the hold window; what reaches ``record_utterance`` is one finished utterance
of text.

The threading, stated once because everything below depends on it: the
WebSocket handler runs on the event loop, and the orchestrator calls the four
roles from worker threads (``asyncio.to_thread``). So the queue between them is
a plain ``queue.Queue``, states and messages go back through
``run_coroutine_threadsafe``, and nothing on the loop side ever blocks.

Security (decision 9): the link is assumed to be on the public internet. TLS is
required unless the brain is on loopback behind a proxy, every device has its
own pre-shared token compared with ``hmac.compare_digest``, and a missing or
late ``hello`` closes the socket. Tokens and audio are never logged.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import dataclasses
import hmac
import ipaddress
import itertools
import json
import logging
import queue
import re
import secrets
import ssl
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from jarvis.audio.voder_client import build_voder
from jarvis.audio.whisper_client import build_transcriber
from jarvis.core.speech import speakable, split_sentences
from jarvis.remote import protocol as P
from jarvis.remote.addressing import (
    MODE_LABEL,
    DeviceModes,
    HoldWindow,
    Mode,
    Routed,
    apply_mode_command,
    route,
    strip_address,
)
from jarvis.remote.firmware import Firmware, FirmwareStore, refusal
from jarvis.remote import pairing, powerlog
from jarvis.remote.intake import AudioIntake
from jarvis.skills.edge import EdgeTools

log = logging.getLogger(__name__)

#: A frame of silence handed to the wake-word role, which on this path is not a
#: detector at all — the addressing gate is.
_SILENT_FRAME = np.zeros(1280, dtype=np.int16)

#: How long a bad token costs *that address* before it may try again, doubling
#: per failure and cleared by a success. The point is to make guessing slow
#: without locking out the Pi in the hall after somebody fat-fingers an .env.
_AUTH_BACKOFF_S = 2.0
_AUTH_BACKOFF_MAX_S = 30.0

#: `clientLog` lines are capped by the protocol; this is how many a minute.
_CLIENT_LOG_PER_MIN = 30

#: How long an edge has to answer a `call`. A tool does something quick and
#: says so (the ringing, the timer itself, run on after the answer).
CALL_TIMEOUT_S = 8.0
#: The edge tool a notification goes to, and how many wait for an edge that
#: is away (the oldest go first).
NOTIFY_TOOL = "notify"
NOTIFY_QUEUE = 20
#: and how long one may be: it is shown on a watch
MAX_NOTIFY_TEXT = 300
#: The edge tool that sends the power log up (``fetch_power_log``), and how
#: long the whole upload may take: a full day is under 1 MB.
POWER_TOOL = "send_power_log"
POWER_FETCH_TIMEOUT_S = 120.0


class Cancelled(Exception):
    """Re-exported so callers don't have to know it comes from the interrupter."""


class EdgeConnection:
    """One edge socket, and what the brain knows about it."""

    def __init__(self, ws, device_id: str) -> None:
        self.ws = ws
        self.device_id = device_id
        #: only a connection that asked for speech gets `speech` messages, and
        #: it gets them on its own socket — never a broadcast, never replayed
        self.speech_on = False
        self.mic_on = True
        self.speech_sample_rate = 0
        self.log_budget = _CLIENT_LOG_PER_MIN
        self.log_window = time.monotonic()

    async def send(self, msg: dict) -> bool:
        try:
            await self.ws.send(json.dumps(msg))
            return True
        except Exception as exc:  # noqa: BLE001 — a closed socket is normal
            log.debug("send to %s failed: %s", self.device_id, exc)
            return False

    def allow_client_log(self) -> bool:
        now = time.monotonic()
        if now - self.log_window > 60:
            self.log_window = now
            self.log_budget = _CLIENT_LOG_PER_MIN
        if self.log_budget <= 0:
            return False
        self.log_budget -= 1
        return True


class TextConnection(EdgeConnection):
    """M10: a room with no socket, microphone or speaker of its own (the Voice
    PE, through Home Assistant). What JARVIS says to it is collected as text
    for the /converse answer; it never asks for speech, so ``RemoteLink.say``
    sends the text and returns without waiting on a playback.

    What it says between /converse calls (a turn past the limit, a background
    job's notice or question) goes to ``late(line)`` (M10 part D: said on the
    Voice PE), except the standby line: nobody needs telling that JARVIS
    stopped listening to a room that is not listening either."""

    def __init__(self, device_id: str, late=None) -> None:
        super().__init__(None, device_id)
        #: the lines of the /converse call in progress, or None between calls
        self.lines: list[str] | None = None
        #: ``(line) -> None``, on the event loop; None = logged, not delivered
        self.late = late
        #: the orchestrator just went to standby: its next line is the standby line
        self._standby_next = False
        #: when it was last asked a question (a line ending in "?"), monotonic
        self.asked_at: float | None = None

    async def send(self, msg: dict) -> bool:
        kind = msg.get("type")
        if kind == P.S2C.STATE:
            self._standby_next = msg.get("value") == "standby"
            return True
        if kind == P.S2C.TEXT and msg.get("from", "jarvis") != "system":
            line = (msg.get("text") or "").strip()
            if not line:
                return True
            standby, self._standby_next = self._standby_next, False
            if not standby:
                # a statement after the question: that question is over
                self.asked_at = time.monotonic() if line.endswith("?") else None
            if self.lines is not None:
                self.lines.append(line)
            elif standby:
                log.debug("%s: the standby line, not announced: %r", self.device_id, line)
            elif self.late is not None:
                self.late(line)
            else:
                log.info("%s: said after its /converse answer, not delivered: %r",
                         self.device_id, line[:120])
        return True


@dataclass
class DeviceSession:
    """Per-connection state the server owns: the mode, the hold window, and the
    task watching it."""

    connection: EdgeConnection
    mode: str
    previous_mode: str | None
    window: HoldWindow
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    #: the firmware version it reported in `hello`; None = cannot flash itself
    fw: str | None = None
    #: an update asked for by voice, announced once the reply has played
    pending_ota: Firmware | None = None
    #: and whether it was "force update": past every version check
    pending_force: bool = False
    #: `call`s sent and not yet answered: id -> the future its `result` resolves
    calls: dict[str, asyncio.Future] = field(default_factory=dict)
    #: a power log upload under way: resolved with the file count on `done`
    upload: asyncio.Future | None = None
    #: M11: a request made while another room held the floor, waiting for it
    waiting: asyncio.Task | None = None
    #: M11 part D: after an announcement in this room, what it hears until
    #: then is taken as addressed ("explain it" needs no name)
    follow_up_until: float = float("-inf")
    #: what was announced in this room lately: (text, when), to know it again
    announced: list = field(default_factory=list)
    #: M10: its utterances arrive whole (Home Assistant's transcript of one
    #: request), so there is nothing to hold or merge, and no mode commands
    whole: bool = False
    #: and one /converse at a time
    turn_lock: asyncio.Lock | None = None


@dataclass(frozen=True)
class FirmwareUpdate:
    """What ``RemoteServer.update_firmware`` did: ``sent`` (announced, or
    about to be), ``current`` (it runs that already), ``dev`` / ``newer`` (it
    runs a dev build or a later version, which it would refuse to replace —
    ``running`` says which), ``none`` (nothing staged), ``unsupported`` (the
    edge never said what it runs), ``offline``."""

    status: str
    version: str = ""
    device_id: str = ""
    running: str = ""


@dataclass
class PendingPair:
    """A device waiting for its code to be confirmed."""

    secret: pairing.Secret
    approved: asyncio.Future


@dataclass(frozen=True)
class ToolResult:
    """What a ``call`` to an edge tool came to: ``ok`` / ``failed`` (the edge
    answered, ``say`` is its line), ``timeout``, ``offline`` (no edge, or it
    went away), ``unsupported`` (the edge never declared that tool)."""

    status: str
    say: str = ""


@dataclass(frozen=True)
class PowerFetch:
    """What ``fetch_power_log`` came to: ``ok`` (``files`` came up),
    ``offline``, ``unsupported`` (no ``send_power_log``), ``timeout``,
    ``failed``. ``report``/``spoken`` read whatever the brain has for the
    day, fetched now or not."""

    status: str
    files: int = 0
    report: str = ""
    spoken: str = ""


class EdgeControl:
    """What a skill may ask of the connected edges (``ctx.edges``).

    Skills run on a worker thread (the orchestrator's ``asyncio.to_thread``),
    so each call hops onto the server's loop and waits for the answer. Never
    call it from the loop itself.
    """

    def __init__(self, server: "RemoteServer", timeout_s: float = 5.0) -> None:
        self._server = server
        self._timeout_s = timeout_s

    def update_firmware(self, force: bool = False) -> FirmwareUpdate:
        loop = self._server.link._loop
        if loop is None or not loop.is_running():
            return FirmwareUpdate("offline")
        future = asyncio.run_coroutine_threadsafe(self._server.update_firmware(force=force), loop)
        try:
            return future.result(self._timeout_s)
        except Exception:  # noqa: BLE001 — a timeout or a closing loop
            future.cancel()
            return FirmwareUpdate("offline")

    def power_report(self, day: str | None = None) -> PowerFetch:
        """Fetch the watch's power log and read the day (the watch_power skill)."""
        loop = self._server.link._loop
        if loop is None or not loop.is_running():
            return self._server.power_report(PowerFetch("offline"), day)
        future = asyncio.run_coroutine_threadsafe(self._server.fetch_power_log(day=day), loop)
        try:
            return future.result(POWER_FETCH_TIMEOUT_S + CALL_TIMEOUT_S + self._timeout_s)
        except Exception:  # noqa: BLE001 — a timeout or a closing loop
            future.cancel()
            return self._server.power_report(PowerFetch("timeout"), day)

    def call(self, tool: str, args: dict) -> ToolResult:
        """Run an edge tool (``jarvis/skills/edge.py``) and wait for its answer."""
        loop = self._server.link._loop
        if loop is None or not loop.is_running():
            return ToolResult("offline")
        future = asyncio.run_coroutine_threadsafe(self._server.call_tool(tool, args), loop)
        try:
            return future.result(CALL_TIMEOUT_S + self._timeout_s)
        except Exception:  # noqa: BLE001 — a timeout or a closing loop
            future.cancel()
            return ToolResult("offline")


#: M11: an utterance from another device this soon after the floor changed
#: hands is the same words heard in two rooms (one "Hey Jarvis" through an
#: open door), and is dropped rather than queued as a second turn.
ECHO_S = 2.0
#: M10: the same *request* heard by two devices in one room (the laptop's
#: wake word and the Voice PE's both fire on one "Hey Jarvis"). The Voice PE's
#: copy comes later than the laptop's (its own end-of-speech wait, then Home
#: Assistant's Whisper), so words that match are one turn for this long.
SAME_REQUEST_S = 6.0
#: M10, measured live 2026-12-18: one "Hey Jarvis" wakes the laptop and the
#: Voice PE, and their two transcripts can differ entirely ("Cancel Edith." /
#: "Can I sell Edith? Progress."). A request through or beside a Home
#: Assistant room within this long of another device hearing one is that
#: request, heard twice: dropped, whatever its words. Longer than
#: SAME_REQUEST_S because Home Assistant's copy can run on into the laptop's
#: reply before it is sent.
ONE_WAKE_S = 8.0

#: how long a room waits for the floor before its request is given up
FLOOR_WAIT_S = 90.0

#: what a room hears when another holds the floor
ONE_MOMENT = "One moment, sir."
#: M11 part D: the room the owner is in is the last one spoken to, for this long
ROOM_STALE_S = 30 * 60.0
#: and after an announcement there, how long it is heard without the name
FOLLOW_UP_S = 10.0
#: M10: the room a /converse caller is unless it says otherwise (the Voice PE)
CONVERSE_DEVICE = "voice-pe"
#: Home Assistant gives a conversation agent about 30 s: answer within this
CONVERSE_TIMEOUT_S = 25.0
#: what a /converse turn still running at the limit answers
HOLDING = "I'm working on it, sir."
#: and one that never got the floor, because another room's conversation ran on
BUSY = "One moment, sir. I'm in the middle of a conversation in another room."
#: M10 part D: late lines this close together are said as one announcement
LATE_GATHER_S = 0.4
#: A text room (the Voice PE) asked a question has this long to answer it,
#: not the follow-up window's 10 s: the question is spoken there first (late,
#: as an announcement, if the /converse answer had gone back), and the answer
#: goes through Home Assistant's own speech-to-text. 2026-12-22: "Yes, hand it
#: to Edith" came after the window and was taken as a new request.
TEXT_ANSWER_S = 40.0


def _words(text: str) -> str:
    """Two transcripts of one sentence, compared: case and punctuation gone."""
    return " ".join(re.findall(r"[a-z0-9']+", (text or "").lower()))


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def same_request(a: str, b: str) -> bool:
    """Two devices' transcripts (``_words``, the address stripped) of one
    request. Not only equal: two Whisper models disagree on a word now and
    then ("turn off the light" / "turn off the lights"). Four in five words
    shared, both ways, and at least two words."""
    if a == b:
        return bool(a)
    # "light"/"lights", "minute"/"minutes": the commonest disagreement
    wa, wb = [_singular(w) for w in a.split()], [_singular(w) for w in b.split()]
    if len(wa) < 2 or len(wb) < 2:
        return False
    sa, sb = set(wa), set(wb)
    return (sum(w in sb for w in wa) / len(wa) >= 0.8
            and sum(w in sa for w in wb) / len(wb) >= 0.8)


#: an announcement is remembered this long, to know it when the room's mic
#: hears it back from the speaker
ANNOUNCED_KEEP_S = 120.0


def _content(text: str) -> list[str]:
    return [w for w in _words(text).split() if len(w) >= 3 or w.isdigit()]


def is_echo(heard: str, said: str) -> bool:
    """``heard`` is mostly ``said``: the room's mic picked up JARVIS's own
    announcement from the speaker (live, 2026-12-14: the laptop heard the
    Nest say "a high security story about Microsoft" and answered it). An
    answer ("explain it", "silence that story") shares a word at most."""
    words = _content(heard)
    if len(words) < 3:
        return False
    said_words = set(_content(said))
    return sum(w in said_words for w in words) / len(words) >= 0.6


# -- the link --------------------------------------------------------------


class RemoteLink:
    """``wake`` + ``mic`` + ``stt`` + ``tts``, backed by an edge over a socket.

    One object satisfies all four roles because the orchestrator only ever
    reaches each through its own attribute — the same trick ``TextIO`` uses.
    """

    def __init__(self, config, *, voder=None) -> None:
        self.config = config
        self.voder = voder if voder is not None else build_voder(
            config.voder.url,
            sample_rate=config.voder.sample_rate,
            timeout_s=config.voder.timeout_s,
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._connection: EdgeConnection | None = None
        #: M4.5: whose turn it is — kept past a disconnect, because the turn in
        #: flight is still that device's
        self._device_id: str | None = None
        self._orchestrator = None

        #: finished utterances waiting for the orchestrator, oldest first
        self._utterances: queue.Queue[str] = queue.Queue()
        self._pending: str | None = None       # popped, not yet "transcribed"
        self._arrival = threading.Event()      # something to read
        self._waiting = False                  # `record_utterance` is blocked
        # "Something the user said is on its way" — see `incoming`.
        self._speaking_now = False
        self._transcribing = 0
        self._holding = False
        #: once words are in flight, wait at least this long past each sign of
        #: life: the hangover, plus Whisper, plus the hold window, plus slack
        self.inflight_extend_s = max(4.0, config.addressing.hold_ms / 1000 + 3.0)
        #: and an absolute ceiling for one capture, so an edge whose detector
        #: jams open cannot hold a turn until the process is killed
        self.inflight_max_s = 60.0

        # speaking
        self._speech_seq = 0
        self._playing: str | None = None
        self._played = threading.Event()
        self._interrupted = threading.Event()
        self._disconnected = threading.Event()
        self.last_avg_logprob: float | None = None
        self.state = "idle"
        #: when the utterance reached the orchestrator, for the per-turn timing
        #: line — the one number that says whether a slow turn was the skill,
        #: the voder or neither
        self._turn_started: float | None = None
        #: M10: how a /converse caller knows its turn is over. ``_took`` counts
        #: the utterances the orchestrator took (and whose they were); ``_idle``
        #: counts the times it went back to listening or to standby. A turn is
        #: over once ``_idle`` has moved past where it stood when the turn's
        #: utterance was taken.
        self._took = 0
        self._took_device: str | None = None
        self._idle = 0
        self._idle_at_take = 0

    # -- wiring (event loop side) -----------------------------------------

    def attach(self, orchestrator) -> None:
        self._orchestrator = orchestrator

    @property
    def conversation(self) -> bool:
        """The conversation window: ByName accepts the next utterance *without*
        the name while this is open.

        It is open for the whole of a wake session, not merely while
        ``record_utterance`` happens to be blocked. The difference is the user
        answering while the reply is still playing, or while an ``_ask`` prompt
        is being spoken: with the narrower rule their answer arrives a fraction
        of a second before JARVIS starts listening for it, and is dropped for
        not saying the name — which is exactly the moment saying the name feels
        most absurd.
        """
        if self._waiting:
            return True
        orchestrator = self._orchestrator
        return bool(orchestrator is not None and orchestrator.running and not orchestrator.standby)

    @property
    def wants_fillers(self) -> bool:
        """M10: "Bear with me, sir." while a turn works is for a room that
        hears it as it happens, not for a text room, which hears only the
        whole answer at the end."""
        return not isinstance(self._connection, TextConnection)

    @property
    def floor_free(self) -> bool:
        """M11: nobody's conversation is in progress, so whichever room speaks
        next may take the floor: JARVIS is in standby, nothing is queued, held,
        in Whisper or playing."""
        if self._connection is None:
            return True
        orchestrator = self._orchestrator
        # `in_session` (the wake session, follow-ups included), not
        # `conversation`: that one is also true on a brain that has not had
        # its first session yet, when the floor is plainly free.
        in_session = bool(getattr(orchestrator, "in_session", False))
        return not (
            in_session
            or self._waiting
            or not self._utterances.empty()
            or self._pending is not None
            or self._playing is not None
            or self._holding
            or self._transcribing
            or self._speaking_now
        )

    def bind_loop(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._loop = loop or asyncio.get_running_loop()

    @property
    def connection(self) -> EdgeConnection | None:
        return self._connection

    @property
    def device_id(self) -> str | None:
        """The edge whose turn it is — what its memory is kept under (M4.5).
        Still that edge after it disconnects: the turn in flight is its."""
        return self._device_id

    @property
    def connected_device_id(self) -> str | None:
        """The edge listening now, or None: a background job's lines go to the
        one it was asked from (the orchestrator's ``_listening_device``)."""
        connection = self._connection
        return connection.device_id if connection is not None else None

    def connect(self, connection: EdgeConnection) -> None:
        if self._device_id is not None and connection.device_id != self._device_id:
            # What the last device said and nobody took is not this device's
            # to be answered — or remembered — for.
            self._pending = None
            while True:
                try:
                    self._utterances.get_nowait()
                except queue.Empty:
                    break
        self._connection = connection
        self._device_id = connection.device_id
        self._disconnected.clear()

    def disconnect(self, connection: EdgeConnection) -> None:
        if self._connection is not connection:
            return
        self._connection = None
        # A closed socket cannot report that it stopped talking, so nothing is
        # on its way any more.
        self._speaking_now = False
        self._transcribing = 0
        self._holding = False
        # A pending `record_utterance` ends the session cleanly rather than
        # waiting out its window against a socket that is gone.
        self._disconnected.set()
        self._interrupted.set()
        self._played.set()
        self._arrival.set()
        self.cancel("the edge disconnected")

    @property
    def incoming(self) -> bool:
        """Something the user said is on its way, and the listening window must
        not give up on it.

        Three ways that is true, and all three matter: the edge's detector is
        open (they are talking *now*), a segment is in Whisper (they have
        stopped, the words are in flight), or the hold window is holding a
        fragment (they paused mid-thought). A window that counted only the
        clock would lapse during any of them — which it did, in a live run,
        with the transcript already logged on the same screen as "Standing by,
        sir."
        """
        return self._speaking_now or self._transcribing > 0 or self._holding

    def set_speaking(self, on: bool) -> None:
        self._speaking_now = bool(on)

    def begin_transcribe(self) -> None:
        self._transcribing += 1

    def end_transcribe(self) -> None:
        self._transcribing = max(0, self._transcribing - 1)

    def set_holding(self, holding: bool) -> None:
        self._holding = bool(holding)

    def submit(self, text: str, *, heard_at: float | None = None) -> None:
        """An utterance got through the gate and the hold window.
        ``heard_at``: when its first words reached the brain (the window held
        it since); the turn's clock starts there, not at the release."""
        text = (text or "").strip()
        if not text:
            return
        now = time.monotonic()
        self._turn_started = min(now, heard_at) if heard_at is not None else now
        self._utterances.put(text)
        self._arrival.set()

    @property
    def turn_started(self) -> float | None:
        """When the turn in progress first reached the brain: the orchestrator
        answers within ``[reasoner] answer_within_s`` of it."""
        return self._turn_started

    def interrupt(self) -> None:
        """The edge's button, or a spoken "stop"."""
        self._interrupted.set()
        self._played.set()
        self.cancel("interrupted")

    def cancel(self, reason: str) -> None:
        orchestrator = self._orchestrator
        if orchestrator is not None:
            orchestrator.interrupter.trigger_cancel(reason)

    def playback_done(self, speech_id: str) -> None:
        if self._playing is None or speech_id == self._playing:
            self._played.set()

    # -- sending from a worker thread -------------------------------------

    def _send(self, msg: dict) -> None:
        """Fire-and-forget from whichever thread. Never raises: a message the
        edge didn't get is not worth ending a turn over."""
        loop, connection = self._loop, self._connection
        if loop is None or connection is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(connection.send(msg), loop)
        except RuntimeError:  # the loop is closing
            pass

    def entering_standby(self) -> None:
        """The orchestrator is dropping to standby: say so as a `state`, before
        the standby line goes out as speech. A battery edge powers down on it
        (and may skip that line — it still reports `playbackDone`)."""
        self._idle += 1
        self.set_state("standby")

    def turn_over(self, device_id: str, took_before: int) -> bool:
        """M10: an utterance of ``device_id``'s was taken after ``took_before``,
        and the orchestrator has since gone back to listening or to standby."""
        return (self._took > took_before and self._took_device == device_id
                and self._idle > self._idle_at_take)

    def set_state(self, value: str) -> None:
        """`idle` / `listening` / `thinking` / `acting` / `speaking` /
        `standby`, plus the mode, which a client watching only `state` would
        otherwise never see."""
        self.state = value
        connection = self._connection
        if connection is None:
            return
        mode = self._mode_of(connection.device_id)
        self._send(P.state(value, mode, connection.mic_on))

    def _mode_of(self, device_id: str) -> str:
        modes = getattr(self, "modes", None)
        if modes is None:
            return self.config.addressing.default_mode
        return modes.get(device_id).mode

    # -- as "wake" ---------------------------------------------------------

    def reset(self) -> None:
        pass

    def triggered(self, frame) -> bool:
        """True when an *addressed* utterance is queued — the equivalent of the
        wake word firing. Un-addressed speech never reaches the queue: the gate
        dropped it before this.

        Not while no edge is connected (known issue #11): ``record_utterance``
        takes nothing then, so a word left queued would wake an empty session
        about once a second. The same device reconnecting still gets it."""
        return not self._disconnected.is_set() and not self._utterances.empty()

    # -- as "mic" ----------------------------------------------------------

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def drain(self) -> None:
        """Half-duplex housekeeping the local mic needs and this doesn't: while
        JARVIS speaks, the edge isn't feeding its segmenter at all."""

    def read(self, timeout: float | None = None):
        """``_await_wake``'s loop runs unchanged; there is no audio to look at,
        so this just paces it and returns silence."""
        self._arrival.wait(timeout if timeout is not None else 1.0)
        self._arrival.clear()
        return _SILENT_FRAME

    def record_utterance(self, window, silence_s, grace, cancel_flag=None, min_speech=3):
        """Pop the next queued utterance, waiting up to ``grace`` for it.

        ``grace`` is the orchestrator's "how long to wait for them to **start**
        talking" — to a microphone, that is all it ever meant, because
        ``record_utterance`` there returns only once the utterance is over, and
        a long sentence costs the window nothing.

        The same has to be true here, and it is not automatic: the words arrive
        as a finished transcript, so their speaking time, the segmenter's
        hangover, Whisper and the hold window would all be charged to the
        window. So while :attr:`incoming` says something is on its way, the
        deadline keeps moving — bounded by :attr:`inflight_max_s`, because an
        edge whose detector jams open must not hold the turn for ever.

        ``window`` and ``silence_s`` belong to a microphone and mean nothing
        here. Returns non-empty dummy audio (as ``TextIO`` does) when there is
        an utterance, and silence when the window lapsed.
        """
        started = time.monotonic()
        grace = max(0.0, float(grace))
        connection = self._connection
        if isinstance(connection, TextConnection) and connection.asked_at is not None \
                and started - connection.asked_at < TEXT_ANSWER_S:
            # asked a question: it has until TEXT_ANSWER_S after the asking
            grace = max(grace, connection.asked_at + TEXT_ANSWER_S - started)
        deadline = started + grace
        ceiling = deadline + self.inflight_max_s
        self._idle += 1
        self._waiting = True
        try:
            while True:
                if cancel_flag is not None and cancel_flag.is_set():
                    return np.zeros(0, dtype=np.float32)
                if self._disconnected.is_set():
                    return np.zeros(0, dtype=np.float32)
                try:
                    self._pending = self._utterances.get(timeout=0.1)
                    return np.ones(1600, dtype=np.float32) * 0.1
                except queue.Empty:
                    pass
                now = time.monotonic()
                if self.incoming:
                    deadline = min(ceiling, max(deadline, now + self.inflight_extend_s))
                if now >= deadline or now >= ceiling:
                    return np.zeros(0, dtype=np.float32)
        finally:
            self._waiting = False

    # -- as "stt" ----------------------------------------------------------

    def transcribe(self, audio, cancel=None) -> str:
        """Already transcribed, out on the GPU box, before the gate saw it."""
        text, self._pending = self._pending, None
        if text and isinstance(self._connection, TextConnection):
            self._connection.asked_at = None  # answered
        if text:
            self._idle_at_take = self._idle
            self._took_device = self._device_id
            self._took += 1
        return text or ""

    # -- as "tts" ----------------------------------------------------------

    def say(self, text: str) -> None:
        """Speak one answer: text first, then sentence by sentence to the voder
        and out to the edge. Blocks until the edge says it finished playing, or
        until an interrupt — which keeps the orchestrator's half-duplex
        assumption true over a network.

        Never raises. A disconnect or an interrupt mid-answer drops the unsent
        sentences and returns; the *next* ``record_utterance`` is what ends the
        session, so the orchestrator's own Cancelled handling stays the only
        path out.
        """
        text = (text or "").strip()
        if not text:
            return
        print(f"Jarvis: {text}", flush=True)  # the legacy visible transcript
        connection = self._connection
        if connection is None:
            return

        spoken = speakable(text)
        self._send(P.text(spoken or text))
        if not connection.speech_on or not getattr(self.voder, "available", False):
            return

        self.set_state("speaking")
        self._speech_seq += 1
        speech_id = f"s{self._speech_seq}"
        self._playing = speech_id
        self._played.clear()
        self._interrupted.clear()

        parts = split_sentences(spoken)
        seconds = 0.0
        sent_final = False
        said_at = time.monotonic()
        first_part_ms: int | None = None
        for i, part in enumerate(parts):
            if self._interrupted.is_set() or self._connection is None:
                break
            out = self.voder.speak_or_none(part)
            if out is None:  # the voder went away mid-answer: text only
                break
            pcm, rate = out
            seconds += len(pcm) / max(1, rate)
            final = i == len(parts) - 1
            self._send(P.speech(speech_id, i, part, P.encode_pcm(pcm), rate, final))
            sent_final = final
            if first_part_ms is None:
                first_part_ms = int((time.monotonic() - said_at) * 1000)
                if self._turn_started is not None:
                    log.info(
                        "turn: utterance -> answer %dms, -> first speech %dms "
                        "(%d sentence(s))",
                        int((said_at - self._turn_started) * 1000),
                        int((time.monotonic() - self._turn_started) * 1000),
                        len(parts),
                    )
        if not sent_final:
            # Whatever was left is not coming: tell the edge so it doesn't wait
            # for a `final` it will never get.
            self._send(P.event("stopPlayback", {"id": speech_id}))
            self._playing = None
            return

        # Wait for the edge to finish playing. The timeout is the audio's own
        # length plus slack: a wedged edge must not hold the turn for ever.
        self._played.wait(timeout=min(seconds + 10.0, 120.0))
        self._playing = None

    def close(self) -> None:
        pass


# -- the server ------------------------------------------------------------


def build_ssl_context(config) -> ssl.SSLContext | None:
    """TLS for the listener, or ``None`` when there is none to build.

    Refuses a non-loopback bind without TLS: the link is assumed to be on the
    public internet, and unencrypted speech on it is not a trade-off anybody
    chose, it is one they didn't notice.
    """
    server = config.server
    if server.tls_enabled:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(server.tls_cert, server.tls_key)
        return context
    if _is_loopback(server.host):
        return None  # a reverse proxy in front, or a dev box
    if server.allow_insecure:
        log.warning(
            "!! [server] allow_insecure: listening on %s with no TLS. Everything "
            "said in the room crosses the network in clear. LAN and development "
            "only — set tls_cert/tls_key, or listen on 127.0.0.1 behind a proxy.",
            server.host,
        )
        return None
    raise RuntimeError(
        f"refusing to listen on {server.host}:{server.port} without TLS. Set "
        f"[server] tls_cert/tls_key, bind 127.0.0.1 behind a TLS-terminating "
        f"reverse proxy, or (LAN/dev only) set allow_insecure = true."
    )


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "::1", "localhost", "")


class RemoteServer:
    """The WebSocket listener: auth, the addressing gate, the hold window, and
    the intake. Everything it decides ends up as one call into ``RemoteLink``."""

    def __init__(
        self,
        config,
        link: RemoteLink,
        *,
        transcriber=None,
        modes: DeviceModes | None = None,
        tokens: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.link = link
        self.transcriber = transcriber if transcriber is not None else build_transcriber(
            config.whisper.url, config.whisper.timeout_s
        )
        self.modes = modes if modes is not None else DeviceModes(
            config.remote_dir, config.addressing.default_mode
        )
        link.modes = self.modes
        self.tokens = tokens if tokens is not None else dict(config.edge_tokens)
        #: tokens handed out by pairing (data/remote/tokens.json), next to .env's
        self.paired = pairing.TokenStore(config.remote_dir)
        #: devices waiting for their pairing code to be confirmed, by device id
        self._pending: dict[str, PendingPair] = {}
        self.firmware = FirmwareStore(config.firmware_dir)
        self.edges = EdgeControl(self)
        #: what each edge said it can do (jarvis/skills/edge.py)
        self.tools = EdgeTools(config.remote_dir)
        #: called (on the loop) with the device id when an edge's tool list
        #: changed — `serve` retrains the classifier then
        self.on_tools_changed = None
        #: notifications waiting for an edge that is away, per device
        self.outbox: dict[str, deque[str]] = {}
        self._call_ids = itertools.count(1)
        # Parsed here so a mistyped CIDR stops the brain at startup rather than
        # quietly disabling the thing that tells clients apart.
        self._trusted_networks = config.server.trusted_networks()
        self.sessions: dict[str, DeviceSession] = {}
        #: M11: when the floor last changed hands (`_floor_for`), and the ids of
        #: the lines said to a room that does not hold it
        #: (device, when) it last took the floor by speaking (`_give_floor`)
        self._floor_taken: tuple[str | None, float] = (None, float("-inf"))
        self._aside_seq = 0
        #: what was said to JARVIS lately: (device, words, when), to recognise
        #: the same words arriving from a second room
        self._said: deque = deque(maxlen=8)
        #: M11 part D: device -> when it was last spoken to (`owner_room`)
        self._heard: dict[str, float] = {}
        #: M10 part D: ``async (device_id, text)``, what says a text room's
        #: late lines (the announcer's ``say_in``); None = they are logged
        self.late_lines = None
        #: ``() -> bool``: a voice satellite (the Voice PE) heard its wake word
        #: and is taking a request now (``announce.satellite_probe``, a Home
        #: Assistant read). None: nothing to ask, the laptop answers as before
        self.satellite_awake = None
        self._late: dict[str, list[str]] = {}
        self._late_tasks: dict[str, asyncio.Task] = {}
        #: client key -> when it may try again, and how many times it has failed
        self._backoff: dict[str, float] = {}
        self._failures: dict[str, int] = {}

    # -- auth ----------------------------------------------------------

    def client_key(self, ws) -> str:
        """Who this connection is, for the backoff and the log.

        Normally the socket's own address. Behind something that terminates TLS
        in front of the brain — a Cloudflare Tunnel, a reverse proxy — every
        connection arrives from 127.0.0.1 instead, and keying the backoff on
        that would let one stranger guessing tokens lock out the real edge. So
        when ``[server] trusted_proxy_header`` is set **and the connection came
        from loopback**, the header wins.

        The trust condition is the whole of the security argument: only
        something that sits in front of the brain can set a header we did not
        put there ourselves. From anywhere else the header is a claim the client
        made about itself, and believing it would hand every guesser a way to
        wipe their own backoff by inventing an address.

        Loopback is trusted implicitly (a proxy on this machine). A proxy that
        is *not* on loopback — ``cloudflared`` in a container reaching the brain
        over the Docker bridge, or a proxy on another host — has to be named in
        ``[server] trusted_proxy_peers``.
        """
        try:
            direct = str(ws.remote_address[0])
        except Exception:  # noqa: BLE001
            return "?"
        header = self.config.server.trusted_proxy_header
        if header and self._peer_is_trusted(direct):
            try:
                value = ws.request.headers.get(header) or ""
            except Exception:  # noqa: BLE001
                value = ""
            # X-Forwarded-For is a chain; the client is the first entry.
            first = value.split(",")[0].strip()
            if first:
                return first
        return direct

    def _peer_is_trusted(self, address: str) -> bool:
        """May this peer tell us who the real client is?"""
        if _is_loopback(address):
            return True
        if not self._trusted_networks:
            return False
        try:
            parsed = ipaddress.ip_address(address)
        except ValueError:
            return False
        return any(parsed in network for network in self._trusted_networks)

    def _prune_backoff(self) -> None:
        """Forget addresses whose backoff has long passed. On the open internet
        the key space is every address there is, so this table cannot be allowed
        to grow for the life of the process."""
        if len(self._backoff) < 256:
            return
        now = time.monotonic()
        stale = [key for key, until in self._backoff.items() if until + 3600 < now]
        for key in stale:
            self._backoff.pop(key, None)
            self._failures.pop(key, None)

    def _authorise(self, msg: dict) -> str | None:
        """The token for this device, compared in constant time. Returns an
        error string, or ``None`` when it is allowed."""
        device_id = msg.get("device_id", "")
        given = str(msg.get("token", ""))
        # .env's token, and the one pairing handed out: either will do. Both
        # are compared, each in constant time.
        expected = [t for t in (self.tokens.get(device_id), self.paired.get(device_id)) if t]
        matches = [hmac.compare_digest(given, str(t)) for t in expected]
        # Same answer either way: "no such device" and "wrong token" are the
        # same sentence to whoever is guessing.
        return None if any(matches) else "unauthorized"

    def _refused(self, peer: str, device_id) -> None:
        """Per address, and doubling: the point is to make guessing slow, not
        to lock out the Pi in the hall after somebody fat-fingers an .env."""
        failures = self._failures[peer] = self._failures.get(peer, 0) + 1
        step = min(_AUTH_BACKOFF_MAX_S, _AUTH_BACKOFF_S * 2 ** (failures - 1))
        self._backoff[peer] = time.monotonic() + step
        log.warning("refused %s from %s (attempt %d, %.0fs)", device_id, peer, failures, step)

    # -- firmware, over plain HTTP on the same port -----------------------

    async def process_request(self, connection, request):
        """``GET /firmware``: the device's staged OTA image (``firmware.py``).

        Same port, same tunnel, same token as the WebSocket — sent as
        ``Authorization: Bearer <token>`` with ``X-Jarvis-Device: <id>`` — and
        the same per-address backoff, so this is not a second door for
        guessing. Every other path goes on to the WebSocket handshake.
        """
        from http import HTTPStatus

        from websockets.datastructures import Headers
        from websockets.http11 import Response

        path = request.path.split("?", 1)[0]
        if path == P.PAIR_PATH:
            return self._http_pair(connection, request)
        if path not in (P.FIRMWARE_PATH, P.NOTIFY_PATH, P.POWER_PATH):
            return None
        device_id, refusal = self._http_auth(connection, request)
        if refusal is not None:
            return refusal
        if path == P.NOTIFY_PATH:
            return await self._http_notify(connection, request, device_id)
        if path == P.POWER_PATH:
            return await self._http_power(connection, request, device_id)

        image = self.firmware.get(device_id)
        if image is None:
            return connection.respond(HTTPStatus.NOT_FOUND, "no firmware staged\n")
        try:
            body = await asyncio.to_thread(image.path.read_bytes)
        except OSError:
            return connection.respond(HTTPStatus.NOT_FOUND, "no firmware staged\n")
        log.info("serving firmware %s (%d bytes) to %s", image.version, len(body), device_id)
        headers = Headers(
            [
                ("Content-Type", "application/octet-stream"),
                ("Content-Length", str(len(body))),
                # Through a tunnel: never let a cache hand this to anyone else.
                ("Cache-Control", "no-store"),
                ("X-Firmware-Version", image.version),
                ("X-Firmware-Sha256", image.sha256),
                ("Connection", "close"),
            ]
        )
        return Response(200, "OK", headers, body)

    def _http_auth(self, connection, request):
        """``(device_id, None)``, or ``(None, the refusal to send)``: the
        device's own token as ``Authorization: Bearer``, named by
        ``X-Jarvis-Device``, with the WebSocket's per-address backoff."""
        from http import HTTPStatus

        peer = self.client_key(connection)
        self._prune_backoff()
        if time.monotonic() < self._backoff.get(peer, 0.0):
            return None, connection.respond(HTTPStatus.TOO_MANY_REQUESTS, "slow down\n")
        device_id = request.headers.get("X-Jarvis-Device", "")
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or self._authorise(
            {"device_id": device_id, "token": token.strip()}
        ):
            self._refused(peer, device_id or "?")
            return None, connection.respond(HTTPStatus.UNAUTHORIZED, "unauthorized\n")
        self._backoff.pop(peer, None)
        self._failures.pop(peer, None)
        return device_id, None

    async def _http_notify(self, connection, request, device_id: str):
        """``GET /notify?text=...``: a notification for that device's edge
        (``python -m jarvis notify``). A GET, because this port speaks the
        WebSocket handshake and nothing with a body."""
        from http import HTTPStatus

        query = parse_qs(urlsplit(request.path).query)
        text = " ".join((query.get("text") or [""])[0].split())[:MAX_NOTIFY_TEXT]
        if not text:
            return connection.respond(HTTPStatus.BAD_REQUEST, "text= is empty\n")
        status = await self.notify(text, device_id)
        log.info("notify for %s: %s", device_id, status)
        return connection.respond(HTTPStatus.OK, f"{status}\n")

    def _http_pair(self, connection, request):
        """``GET /pair?code=NNNNNN``: confirm a device's pairing code. Takes
        the admin secret (``data/remote/admin.token``), never a device token:
        approving a new device is the brain's owner's call."""
        from http import HTTPStatus

        peer = self.client_key(connection)
        self._prune_backoff()
        if time.monotonic() < self._backoff.get(peer, 0.0):
            return connection.respond(HTTPStatus.TOO_MANY_REQUESTS, "slow down\n")
        scheme, _, given = request.headers.get("Authorization", "").partition(" ")
        admin = pairing.admin_secret(self.config.remote_dir)
        if scheme.lower() != "bearer" or not hmac.compare_digest(given.strip(), admin):
            self._refused(peer, "admin")
            return connection.respond(HTTPStatus.UNAUTHORIZED, "unauthorized\n")
        self._backoff.pop(peer, None)
        self._failures.pop(peer, None)
        code = "".join(ch for ch in (parse_qs(urlsplit(request.path).query).get("code") or [""])[0] if ch.isdigit())
        device_id = self.approve_pairing(code)
        if device_id is None:
            return connection.respond(HTTPStatus.NOT_FOUND, "no device is waiting with that code\n")
        return connection.respond(HTTPStatus.OK, f"paired: {device_id}\n")

    # -- pairing -------------------------------------------------------

    #: how long a device waits for its code to be confirmed, and how many may
    PAIR_TIMEOUT_S = 120.0
    MAX_PENDING_PAIRS = 4

    def approve_pairing(self, code: str) -> str | None:
        """The device showing this code, approved; None if none is."""
        for device_id, pending in self._pending.items():
            if hmac.compare_digest(pending.secret.code, code) and not pending.approved.done():
                pending.approved.set_result(True)
                return device_id
        return None

    async def _pair(self, ws, peer: str, msg: dict) -> None:
        """A device with no token: exchange keys, wait for its code to be
        confirmed, then send it a token sealed with the shared key."""
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        device_id = msg["device_id"]
        if device_id not in self._pending and len(self._pending) >= self.MAX_PENDING_PAIRS:
            await ws.close(P.CLOSE.PAIR_EXPIRED, "too many pairing requests")
            return
        device_pub = base64.b64decode(msg["key"])
        private = X25519PrivateKey.generate()
        brain_pub = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        try:
            shared = private.exchange(pairing.public_key(device_pub))
        except ValueError:  # a low-order point: not a key
            await ws.close(P.CLOSE.BAD_MESSAGE, "bad key")
            return
        secret = pairing.derive(shared, device_id, device_pub, brain_pub)
        pending = PendingPair(secret, asyncio.get_running_loop().create_future())
        old = self._pending.get(device_id)
        if old is not None and not old.approved.done():
            old.approved.set_result(False)  # a newer request from it replaces this one
        self._pending[device_id] = pending
        log.info(
            "pairing request from %s (%s): confirm the code it shows with "
            "`python -m jarvis pair <code>`", device_id, peer,
        )
        try:
            await ws.send(json.dumps(P.pairing(brain_pub, self.PAIR_TIMEOUT_S)))
            closed = asyncio.ensure_future(ws.wait_closed())
            done, _ = await asyncio.wait(
                {pending.approved, closed}, timeout=self.PAIR_TIMEOUT_S,
                return_when=asyncio.FIRST_COMPLETED,
            )
            closed.cancel()
            # Decided: from here on its code approves nothing, closing or not.
            if self._pending.get(device_id) is pending:
                del self._pending[device_id]
            if pending.approved not in done or not pending.approved.result():
                if pending.approved not in done:
                    log.info("pairing request from %s expired", device_id)
                    self._refused(peer, device_id)  # and slows down whoever is asking
                await ws.close(P.CLOSE.PAIR_EXPIRED, "pairing expired")
                return
            token = secrets.token_urlsafe(32)
            self.paired.set(device_id, token)
            nonce, box = pairing.seal(secret.key, device_id, token)
            await ws.send(json.dumps(P.paired(nonce, box)))
            log.info("paired %s", device_id)
            await ws.close(1000, "paired")
        except Exception as exc:  # noqa: BLE001 — the device went away
            log.info("pairing with %s ended: %s", device_id, type(exc).__name__)
        finally:
            if self._pending.get(device_id) is pending:
                del self._pending[device_id]

    async def _http_power(self, connection, request, device_id: str):
        """``GET /power?day=YYYY-MM-DD&fetch=1``: fetch the edge's power log
        (unless ``fetch=0``) and read the day (``python -m jarvis power``)."""
        from http import HTTPStatus

        query = parse_qs(urlsplit(request.path).query)
        day = (query.get("day") or [None])[0]
        if day is not None and not re.match(r"^\d{4}-\d{2}-\d{2}\Z", day):
            return connection.respond(HTTPStatus.BAD_REQUEST, "day=YYYY-MM-DD\n")
        if (query.get("fetch") or ["1"])[0] == "0":
            result = self.power_report(PowerFetch("skipped"), day, device_id)
        else:
            result = await self.fetch_power_log(day=day, device_id=device_id)
        head = (
            f"fetched {result.files} file(s)" if result.status == "ok"
            else f"not fetched: {result.status}"
        )
        return connection.respond(HTTPStatus.OK, f"{head}\n{result.report}\n")

    # -- the power log -------------------------------------------------

    def _power_dir(self, device_id: str) -> Path:
        return self.config.remote_dir / "power" / device_id

    def power_report(self, result: PowerFetch, day: str | None = None,
                     device_id: str | None = None) -> PowerFetch:
        """``result`` with the day's report added, from what the brain has."""
        session = self._session_for(POWER_TOOL)
        device_id = device_id or (session.connection.device_id if session else None) or self._power_device()
        day = day or time.strftime("%Y-%m-%d")
        path = self._power_dir(device_id or "?") / f"{day}.csv"
        if not path.is_file():
            return dataclasses.replace(
                result, report=f"no power log for {day}",
                spoken="There's nothing in the watch's power log for today yet.",
            )
        summary = powerlog.summarize(powerlog.read_rows([path]))
        text = powerlog.report(summary, f"Power log {day}")
        stretches = powerlog.read_stretches(path.with_name(f"{day}-modes.csv"))
        if stretches:
            text += "\n" + powerlog.stretches_report(stretches)
        return dataclasses.replace(result, report=text, spoken=powerlog.spoken(summary))

    def _session_for(self, tool: str | None = None, device_id: str | None = None) -> DeviceSession | None:
        """M11: which connected device a call is for. Named, that one; for a
        tool, one that declared it (the floor holder first); otherwise the
        floor holder, else any. Before M11 this was "the" connected edge."""
        if device_id is not None:
            return self.sessions.get(device_id)
        holder = self.link.connected_device_id
        sessions = sorted(self.sessions.values(), key=lambda s: s.connection.device_id != holder)
        if tool is not None:
            sessions = [
                s for s in sessions
                if tool in {t["name"] for t in self.tools.tools(s.connection.device_id)}
            ] or sessions
        return sessions[0] if sessions else None

    def _power_device(self) -> str | None:
        for device_id in self.tools.devices():
            if any(t["name"] == POWER_TOOL for t in self.tools.tools(device_id)):
                return device_id
        return next(iter(self.tokens), None)

    async def fetch_power_log(self, *, day: str | None = None, device_id: str | None = None,
                              timeout_s: float = POWER_FETCH_TIMEOUT_S) -> PowerFetch:
        """Ask the edge for the power log it has and we lack (``have``: our
        size of each file), then wait for its ``done``."""
        session = self._session_for(POWER_TOOL, device_id)
        if session is None:
            return self.power_report(PowerFetch("offline"), day, device_id)
        device_id = session.connection.device_id
        folder = self._power_dir(device_id)
        have = {p.name: p.stat().st_size for p in folder.glob("*.csv")} if folder.is_dir() else {}
        session.upload = asyncio.get_running_loop().create_future()
        try:
            result = await self.call_tool(POWER_TOOL, {"have": have}, device_id=device_id)
            if result.status != "ok":
                status = "failed" if result.status == "failed" else result.status
                return self.power_report(PowerFetch(status), day, device_id)
            files = await asyncio.wait_for(session.upload, timeout_s)
            if files < 0:
                return self.power_report(PowerFetch("offline"), day, device_id)
        except asyncio.TimeoutError:
            log.warning("power log from %s: no done within %.0f s", device_id, timeout_s)
            return self.power_report(PowerFetch("timeout"), day, device_id)
        finally:
            session.upload = None
        log.info("power log from %s: %d file(s)", device_id, files)
        return self.power_report(PowerFetch("ok", files=files), day, device_id)

    def _file(self, session: DeviceSession, msg: dict) -> None:
        """One ``file`` message: a chunk written at its offset, or ``done``."""
        if msg.get("done"):
            if session.upload is not None and not session.upload.done():
                session.upload.set_result(int(msg.get("files", 0)))
            return
        try:
            data = base64.b64decode(msg["b64"], validate=True)
        except (binascii.Error, ValueError):
            log.warning("file %s: bad base64", msg["name"])
            return
        folder = self._power_dir(session.connection.device_id)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / msg["name"]
        size = path.stat().st_size if path.exists() else 0
        offset = msg["offset"]
        if offset > size:
            # A gap: we lost a chunk. The next fetch asks from `size` again.
            log.warning("file %s: chunk at %d, but we have %d bytes", msg["name"], offset, size)
            return
        with open(path, "r+b" if path.exists() else "wb") as f:
            f.seek(offset)
            f.write(data)
            f.truncate()

    # -- edge tools ----------------------------------------------------

    async def call_tool(
        self, tool: str, args: dict, *, timeout_s: float = CALL_TIMEOUT_S,
        device_id: str | None = None,
    ) -> ToolResult:
        """Send ``call`` to the edge that has ``tool`` (or ``device_id``) and
        wait for its ``result``."""
        session = self._session_for(tool, device_id)
        if session is None:
            return ToolResult("offline")
        device_id = session.connection.device_id
        if tool not in {t["name"] for t in self.tools.tools(device_id)}:
            return ToolResult("unsupported")
        call_id = f"c{next(self._call_ids)}"
        future = asyncio.get_running_loop().create_future()
        session.calls[call_id] = future
        try:
            if not await session.connection.send(P.call(call_id, tool, args)):
                return ToolResult("offline")
            log.info("call %s %s(%s) on %s", call_id, tool, args, device_id)
            return await asyncio.wait_for(future, timeout_s)
        except asyncio.TimeoutError:
            log.warning("call %s %s: %s did not answer", call_id, tool, device_id)
            return ToolResult("timeout")
        finally:
            session.calls.pop(call_id, None)

    def _result(self, session: DeviceSession, msg: dict) -> None:
        future = session.calls.get(msg["id"])
        if future is None or future.done():
            log.debug("result %s: nobody is waiting for it", msg["id"])
            return
        future.set_result(ToolResult("ok" if msg["ok"] else "failed", say=msg.get("say", "")))

    def _notify_device(self) -> str | None:
        """The device a notification is for when nobody said: the one that
        declared ``notify``, else the only one there is."""
        for device_id in self.tools.devices():
            if any(t["name"] == NOTIFY_TOOL for t in self.tools.tools(device_id)):
                return device_id
        return next(iter(self.tokens), None)

    async def notify(self, text: str, device_id: str | None = None) -> str:
        """Show ``text`` on the edge: ``sent``, ``queued`` (it is away; it
        gets it when it connects), or ``unsupported`` (it has no ``notify``)."""
        if device_id is None:
            session = self._session_for(NOTIFY_TOOL)
            declared = session is not None and NOTIFY_TOOL in {
                t["name"] for t in self.tools.tools(session.connection.device_id)
            }
            device_id = (session.connection.device_id if declared else None) or self._notify_device()
        if device_id is None:
            return "unsupported"
        if device_id in self.sessions:
            result = await self.call_tool(NOTIFY_TOOL, {"text": text}, device_id=device_id)
            if result.status in ("ok", "failed"):
                return "sent"
            if result.status == "unsupported":
                return "unsupported"
        self.outbox.setdefault(device_id, deque(maxlen=NOTIFY_QUEUE)).append(text)
        return "queued"

    async def _deliver_outbox(self, session: DeviceSession) -> None:
        """What was notified while the edge was away, oldest first."""
        queue = self.outbox.get(session.connection.device_id)
        while queue and self.sessions.get(session.connection.device_id) is session:
            result = await self.call_tool(
                NOTIFY_TOOL, {"text": queue[0]}, device_id=session.connection.device_id
            )
            if result.status not in ("ok", "failed"):
                break  # gone again, or no notify: keep the rest
            queue.popleft()

    # -- firmware, on request (the update_watch skill) --------------------

    #: if the reply never reports playbackDone, announce anyway after this
    OTA_ANNOUNCE_FALLBACK_S = 30.0

    async def update_firmware(self, force: bool = False) -> FirmwareUpdate:
        """Offer the staged image to the connected edge now, not on its next
        connect. With speech on, the ``ota`` event waits for the reply to
        finish playing (``playbackDone``) so the download does not start while
        JARVIS is still saying so.

        ``force`` ("force update"): past ``refusal`` — a dev build, the same
        version, a newer one — and the event says ``force``, so the edge
        skips its own version checks too (not its battery or checksum)."""
        # The device that can flash itself (the watch), not the laptop.
        session = next((s for s in self.sessions.values() if s.fw), None) or self._session_for()
        if session is None:
            return FirmwareUpdate("offline")
        device_id = session.connection.device_id
        if not session.fw:
            return FirmwareUpdate("unsupported", device_id=device_id)
        image = self.firmware.get(device_id)
        if image is None:
            return FirmwareUpdate("none", device_id=device_id)
        why_not = None if force else refusal(session.fw, image.version)
        if why_not == "current":
            return FirmwareUpdate("current", version=image.version, device_id=device_id)
        if why_not:
            log.info("edge %s runs %s; not offering %s (%s)", device_id, session.fw, image.version, why_not)
            return FirmwareUpdate(why_not, version=image.version, device_id=device_id, running=session.fw)
        log.info("edge %s runs %s; update to %s asked for%s", device_id, session.fw, image.version,
                 " (forced)" if force else "")
        session.pending_ota = image
        session.pending_force = force
        if not session.connection.speech_on:
            await self._announce_pending_ota(session)
        else:
            asyncio.get_running_loop().call_later(
                self.OTA_ANNOUNCE_FALLBACK_S,
                lambda: asyncio.ensure_future(self._announce_pending_ota(session)),
            )
        return FirmwareUpdate("sent", version=image.version, device_id=device_id)

    async def _announce_pending_ota(self, session: DeviceSession) -> None:
        image, session.pending_ota = session.pending_ota, None
        force, session.pending_force = session.pending_force, False
        if image is not None and self.sessions.get(session.connection.device_id) is session:
            data = image.announcement(P.FIRMWARE_PATH)
            if force:
                data["force"] = True
            await session.connection.send(P.event("ota", data))

    # -- the connection ------------------------------------------------

    async def handle(self, ws) -> None:
        peer = self.client_key(ws)
        self._prune_backoff()
        if time.monotonic() < self._backoff.get(peer, 0.0):
            await ws.close(P.CLOSE.UNAUTHORIZED, "slow down")
            return

        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=self.config.server.hello_timeout_s)
        except (asyncio.TimeoutError, Exception):  # noqa: BLE001
            await ws.close(P.CLOSE.BAD_PROTOCOL, "no hello")
            return

        ok, msg = P.validate_c2s(raw)
        if ok and msg.get("type") == P.C2S.PAIR:
            if msg["protocol"] != P.PROTOCOL_VERSION:
                await ws.close(P.CLOSE.BAD_PROTOCOL, f"this brain speaks {P.PROTOCOL_VERSION}")
                return
            await self._pair(ws, peer, msg)
            return
        if not ok or msg.get("type") != P.C2S.HELLO:
            # Before `hello`, a malformed message closes the socket.
            await ws.close(P.CLOSE.BAD_PROTOCOL, msg if isinstance(msg, str) else "hello first")
            return
        if msg["protocol"] != P.PROTOCOL_VERSION:
            await ws.close(
                P.CLOSE.BAD_PROTOCOL,
                f"protocol {msg['protocol']}, this brain speaks {P.PROTOCOL_VERSION}",
            )
            return
        denial = self._authorise(msg)
        if denial:
            self._refused(peer, msg.get("device_id"))
            await ws.close(P.CLOSE.UNAUTHORIZED, denial)
            return
        self._backoff.pop(peer, None)
        self._failures.pop(peer, None)

        device_id = msg["device_id"]
        # M11: any number of devices, one floor (`_floor_for`). The same
        # device again is a reconnect: its old socket goes.
        existing = self.sessions.get(device_id)
        if existing is not None:
            log.info("edge %s reconnected — replacing the old socket", device_id)
            await existing.connection.ws.close(P.CLOSE.SERVER_SHUTDOWN, "replaced")

        connection = EdgeConnection(ws, device_id)
        stored = self.modes.get(device_id)
        session = DeviceSession(
            connection=connection,
            mode=stored.mode,
            previous_mode=stored.previous_mode,
            window=HoldWindow(self.config.addressing.hold_ms,
                              max_hold_ms=self.config.addressing.max_hold_ms),
            fw=msg.get("fw"),
        )
        self.sessions[device_id] = session
        if msg.get("tools") is not None and self.tools.save(device_id, msg["tools"]):
            if self.on_tools_changed is not None:
                self.on_tools_changed(device_id)
        self.link.bind_loop()
        holder = self.link.connection
        if holder is None or holder.device_id == device_id:
            # Alone (the watch on its own, as before M11), or this device
            # reconnecting: it has the floor. Otherwise the floor stays where it
            # is until this room speaks.
            self.link.connect(connection)
        session.task = asyncio.ensure_future(self._hold_loop(session))
        log.info("edge %s connected from %s (mode %s)", device_id, peer, session.mode)
        await connection.send(P.ready(session.mode, speech=False))
        # Another room's conversation is not this device's standby: `standby`
        # is what a battery edge (the watch) powers down on, so a device that
        # joins while another room holds the floor hears `idle`.
        state = self.link.state if self._holds_floor(session) else "idle"
        await connection.send(P.state(state, session.mode, connection.mic_on))
        image = self.firmware.offer(device_id, msg.get("fw"))
        if image is not None:
            log.info("edge %s runs %s; offering firmware %s", device_id, msg["fw"], image.version)
            await connection.send(P.event("ota", image.announcement(P.FIRMWARE_PATH)))
        if self.outbox.get(device_id):
            # Not awaited here: the answers come in through the loop below.
            asyncio.ensure_future(self._deliver_outbox(session))

        intake = AudioIntake(
            lambda pcm: asyncio.to_thread(self.transcriber.transcribe_full, pcm),
            send=connection.send,
        )
        try:
            async for raw in ws:
                await self._message(session, intake, raw)
        except Exception as exc:  # noqa: BLE001 — a dropped link is not an error
            log.info("edge %s disconnected: %s", device_id, type(exc).__name__)
        finally:
            for task in (session.task, session.waiting):
                if task is None:
                    continue
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            session.window.clear()
            for future in session.calls.values():
                if not future.done():
                    future.set_result(ToolResult("offline"))
            if session.upload is not None and not session.upload.done():
                session.upload.set_result(-1)  # gone mid-upload
            # A reconnect registers its new session before this (replaced)
            # socket's cleanup gets here: only remove our own.
            if self.sessions.get(device_id) is session:
                del self.sessions[device_id]
            held = self._holds_floor(session)
            self.link.disconnect(connection)
            log.info("edge %s gone", device_id)
            if held and self.sessions:
                # The watch powering down must not leave JARVIS speaking to
                # nobody while the laptop is right there.
                asyncio.ensure_future(self._hand_over())

    async def _message(self, session: DeviceSession, intake: AudioIntake, raw) -> None:
        connection = session.connection
        ok, msg = P.validate_c2s(raw)
        if not ok:
            # After `hello`, a bad frame gets an error and the socket stays up:
            # one malformed message shouldn't cost the user their conversation.
            await connection.send(P.error(msg))
            return

        kind = msg["type"]
        # M11: what a room says about itself (talking, transcribing, stop,
        # finished playing) touches the conversation only if the conversation
        # is that room's. Another room's words in flight are its own business
        # until they are admitted and it takes the floor (`_floor_for`).
        mine = self._holds_floor(session)
        if kind == P.C2S.AUDIO:
            # Held open across the transcription: the user has stopped talking,
            # but their words are in flight and the listening window must not
            # lapse while Whisper has them.
            if mine:
                self.link.begin_transcribe()
            try:
                heard = await intake.receive(msg)
            finally:
                if mine:
                    self.link.end_transcribe()
            if heard is not None:
                await self._admit(session, heard.text, woke=msg.get("woke") is True)
            return
        if kind == P.C2S.SPEAKING:
            session.window.speaking(msg["on"])
            if mine:
                self.link.set_speaking(msg["on"])
            session.wake.set()
            return
        if kind == P.C2S.INTERRUPT:
            if not self._holds_floor(session):
                log.info("interrupt from %s ignored: not its conversation", connection.device_id)
                return
            log.info("interrupt from %s", connection.device_id)
            session.window.clear()
            self.link.set_holding(False)
            self.link.interrupt()
            return
        if kind == P.C2S.CONTROL:
            await self._control(session, msg["action"], msg.get("args") or {})
            return
        if kind == P.C2S.RESULT:
            self._result(session, msg)
            return
        if kind == P.C2S.FILE:
            self._file(session, msg)
            return

    async def _control(self, session: DeviceSession, action: str, args: dict) -> None:
        connection = session.connection
        if action == P.CONTROL.SET_SPEECH:
            connection.speech_on = bool(args.get("on", True))
            rate = args.get("sample_rate")
            if isinstance(rate, int) and 0 < rate <= 48000:
                connection.speech_sample_rate = rate
            await connection.send(P.ready(session.mode, connection.speech_on))
            return
        if action == P.CONTROL.MIC:
            connection.mic_on = bool(args.get("on", True))
            await connection.send(P.state(self.link.state, session.mode, connection.mic_on))
            return
        if action == P.CONTROL.PLAYBACK_DONE:
            if not self._holds_floor(session):
                return  # its "one moment", not the conversation's answer
            self.link.playback_done(str(args.get("id", "")))
            self.link.set_state("idle")
            await self._announce_pending_ota(session)
            return
        if action == P.CONTROL.SET_MODE:
            await self._set_mode(session, args.get("mode"))
            return
        if action == P.CONTROL.CLIENT_LOG:
            if connection.allow_client_log():
                level = str(args.get("level", "info"))
                line = str(args.get("text", ""))[: P.MAX_CLIENT_LOG]
                log.log(
                    logging.WARNING if level in ("warn", "warning", "error") else logging.INFO,
                    "[%s] %s", connection.device_id, line,
                )
            return
        await connection.send(P.error(f'unknown control action "{action}"'))

    # -- the gate ------------------------------------------------------

    async def _admit(self, session: DeviceSession, text: str, *, woke: bool = False,
                     deferred: bool = False) -> str | None:
        """One transcript, through the mode commands and then the gate.

        ``woke``: the edge's own wake word fired in this segment (M11). It is
        logged, and deliberately **not** treated as the address: measured on
        real speech, "Hey Travis, pass me the remote" wakes openWakeWord at
        0.82–0.88. The wake word decides what leaves the room; the name in
        the transcript still decides what JARVIS acts on, so a false wake
        costs one transcription and nothing else."""
        connection = session.connection
        if session.whole:
            # Home Assistant only sends what followed the wake word: addressed
            # by definition. "Stop listening" there is a request, not this
            # room's mode (it has no microphone of its own to pause).
            stripped = strip_address(text, self.config.addressing.names)
            routed = Routed("jarvis", text=stripped or text.strip(), addressed=True, bare=False)
        else:
            routed = route(
                text,
                mode=session.mode,
                names=self.config.addressing.names,
                # The conversation window: the orchestrator is listening for a
                # reply, or a fragment of this thought is already being held. Only
                # this room's conversation counts (M11): another room's open
                # window must not let this one skip the name.
                conversation=(self._holds_floor(session) and self.link.conversation)
                or session.window.held
                # M11 part D: JARVIS just announced something in this room
                or self._following_up(session, text),
                # the wake word fired, or a paused push-to-talk device's hold: a
                # deliberate call, which ends a pause whatever Whisper wrote
                deliberate=woke or (session.mode == Mode.IGNORE
                                    and session.previous_mode == Mode.PUSHTOTALK),
            )
        if woke and routed.kind == "dropped":
            log.info("woke on %s but not addressed (a false wake?): %r",
                     connection.device_id, text)
            # Tell the edge, so its gate closes now rather than sending what
            # the room says next (2026-12-28: two minutes of a video).
            await connection.send(P.state("standby", session.mode, connection.mic_on))

        if routed.kind == "mode":
            await self._set_mode(session, routed.to)
            return
        if routed.kind == "jarvis" and routed.resume:
            log.info("%s called JARVIS while paused: the pause is over",
                     session.connection.device_id)
            await self._set_mode(session, "previous")
        if routed.kind == "mic":
            connection.mic_on = routed.on
            await connection.send(P.event("mic", {"on": routed.on}))
            await connection.send(P.state(self.link.state, session.mode, connection.mic_on))
            log.info("mic %s on %s", "on" if routed.on else "off", connection.device_id)
            return
        if routed.kind == "dropped":
            # `heard` already went out: "it heard me and decided I wasn't
            # talking to it" and "it didn't hear me" are different problems.
            log.debug("dropped (%s): %r", routed.reason, routed.text or text)
            return
        if routed.kind != "jarvis":
            return

        if woke and not session.whole and not deferred and not self._keeps_wake(session, text) \
                and await self._satellite_awake():
            # One "Hey Jarvis", the laptop and the Voice PE: the Voice PE
            # answers (2026-12-19, the owner in the bedroom). Its copy comes
            # later; this one waits for it.
            if session.waiting is not None and not session.waiting.done():
                session.waiting.cancel()
            session.waiting = asyncio.ensure_future(
                self._defer_to_satellite(session, text, woke, time.monotonic()))
            return "waiting"

        if not self._holds_floor(session):
            if not await self._floor_for(session, text, woke=woke):
                waiting = session.waiting is not None and not session.waiting.done()
                return "waiting" if waiting else "dropped"
            connection = session.connection
        self._said.append((session.connection.device_id, self._request_words(text),
                           time.monotonic()))
        self._heard[session.connection.device_id] = self._now()

        if routed.bare or session.whole:
            # The name on its own, or (M10) a whole request from Home
            # Assistant. Nothing to hold and nothing to merge it with: let the
            # orchestrator answer it now.
            self.link.submit(routed.text.strip() if session.whole else text.strip())
            await connection.send(P.state("thinking", session.mode, connection.mic_on))
            return "submitted"

        session.window.add(routed.text)
        self.link.set_holding(True)
        session.wake.set()
        # Still *listening* — words are being held — as opposed to thinking,
        # which is the orchestrator having the whole utterance.
        await connection.send(P.state("listening", session.mode, connection.mic_on))

    async def _set_mode(self, session: DeviceSession, to) -> None:
        connection = session.connection
        before = session.mode
        session.mode, session.previous_mode = apply_mode_command(
            to, session.mode, session.previous_mode
        )
        self.modes.set(connection.device_id, session.mode, session.previous_mode)
        if session.mode != Mode.PUSHTOTALK:
            connection.mic_on = True
        await connection.send(
            P.event("modeChanged", {"mode": session.mode, "previous": before})
        )
        # One short line, because this is the confirmation that the user is not
        # talking into a paused microphone.
        await connection.send(P.text(f"Input: {MODE_LABEL[session.mode]}.", "system"))
        await connection.send(P.state(self.link.state, session.mode, connection.mic_on))
        log.info("mode %s -> %s on %s", before, session.mode, connection.device_id)

    # -- the hold window -----------------------------------------------

    # -- the floor (M11) ---------------------------------------------------

    def _holds_floor(self, session: DeviceSession) -> bool:
        return self.link.connection is session.connection

    async def _floor_for(self, session: DeviceSession, text: str, *, woke: bool = False) -> bool:
        """``session`` spoke to JARVIS without holding the floor. True if it has
        it now; otherwise its words are dropped (an echo of another room) or
        wait for the floor in the background."""
        now = time.monotonic()
        taker, taken_at = self._floor_taken
        just_taken = (
            taker is not None
            and taker == self.link.connected_device_id
            and taker != session.connection.device_id
            and now - taken_at < ECHO_S
        )
        other = self._one_wake(session, now)
        if other is not None:
            log.info("%s: %r dropped, %s heard a request %.1f s before it (one \"Hey Jarvis\", two devices)",
                     session.connection.device_id, text, other[0], now - other[1])
            return False
        if self._echo(session, text, now) or just_taken:
            # One "Hey Jarvis" heard in two rooms: the same words, or (Whisper
            # being Whisper) nearly, from another room a moment after one
            # took the floor by speaking.
            log.info("%s: %r dropped, %s has the floor and spoke %.1f s ago (the same words?)",
                     session.connection.device_id, text, self.link.connected_device_id,
                     now - taken_at)
            return False
        if self.link.floor_free:
            self._give_floor(session)
            return True
        if session.waiting is not None and not session.waiting.done():
            session.waiting.cancel()  # the newer request replaces it
        log.info("%s waits for the floor (%s has it): %r",
                 session.connection.device_id, self.link.connected_device_id, text)
        session.waiting = asyncio.ensure_future(self._wait_for_floor(session, text, woke, now))
        return False

    def _request_words(self, text: str) -> str:
        """What was asked, without "Hey Jarvis": Home Assistant strips the wake
        word, the laptop's Whisper writes it down."""
        stripped = strip_address(text, self.config.addressing.names)
        return _words(stripped if stripped else text)

    def _echo(self, session: DeviceSession, text: str, at: float) -> bool:
        """Another device asked the same thing within SAME_REQUEST_S of ``at``:
        one request heard twice (two rooms through an open door, or M10's two
        devices in one room), answered once, by whoever heard it first."""
        words, me = self._request_words(text), session.connection.device_id
        return any(d != me and abs(t - at) <= SAME_REQUEST_S and same_request(w, words)
                   for d, w, t in self._said)

    def _one_wake(self, session: DeviceSession, at: float) -> tuple[str, float] | None:
        """The device that heard a request within ONE_WAKE_S before ``at``,
        when either it or ``session`` is a Home Assistant room (M10): the
        same "Hey Jarvis", whatever each transcript says. Between two edges
        the words still decide (``_echo``): two rooms with their own
        microphones are two people more often than one."""
        me = session.connection.device_id
        for d, _w, t in reversed(self._said):
            if d == me or not 0 <= at - t <= ONE_WAKE_S:
                continue
            other = self.sessions.get(d)
            if session.whole or (other is not None and other.whole):
                return d, t
        return None

    async def _satellite_awake(self) -> bool:
        """Whether a voice satellite woke too. A failed read is no."""
        probe = self.satellite_awake
        if probe is None:
            return False
        try:
            return bool(await asyncio.to_thread(probe))
        except Exception as exc:  # noqa: BLE001
            log.warning("could not ask whether the Voice PE is awake: %s", exc)
            return False

    async def _defer_to_satellite(self, session: DeviceSession, text: str, woke: bool,
                                  at: float) -> None:
        """The satellite woke on the same "Hey Jarvis": wait up to ONE_WAKE_S
        for its copy, then drop this one. None comes (it heard nothing it
        could send): this room takes it after all."""
        me = session.connection.device_id
        while time.monotonic() - at < ONE_WAKE_S:
            if self.sessions.get(me) is not session:
                return  # it went away
            if self._satellite_heard_since(at - ONE_WAKE_S):
                log.info("%s: %r dropped, the Voice PE heard it too and answers it", me, text)
                return
            await asyncio.sleep(0.1)
        log.info("%s: the Voice PE was awake but sent nothing; %r is answered here", me, text)
        await self._admit(session, text, woke=woke, deferred=True)

    def _satellite_heard_since(self, since: float) -> bool:
        for d, _w, t in self._said:
            other = self.sessions.get(d)
            if t >= since and other is not None and other.whole:
                return True
        return False

    def _quiet_s(self) -> float:
        """How long a waiting room stays quiet before "One moment": the other
        device's copy of the same request may yet arrive, and an echo is
        dropped without a word. Longer with a Home Assistant room (M10),
        whose copy comes later."""
        return SAME_REQUEST_S if any(s.whole for s in self.sessions.values()) else ECHO_S

    def _give_floor(self, session: DeviceSession) -> None:
        before = self.link.connected_device_id
        self.link.connect(session.connection)
        self._floor_taken = (session.connection.device_id, time.monotonic())
        log.info("floor: %s -> %s", before, session.connection.device_id)

    async def _hand_over(self, timeout_s: float = 30.0) -> None:
        """The device with the floor went away (a battery edge powering down,
        one out of range). Once its turn has wound down, give the floor to
        the device that has been connected longest: the always-on one."""
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout_s
        while loop.time() < end:
            if self.link.connection is not None:
                return  # somebody took it by speaking
            if not getattr(self.link._orchestrator, "in_session", False):
                session = next(iter(self.sessions.values()), None)
                if session is not None:
                    self.link.connect(session.connection)
                    log.info("floor: -> %s (the previous holder left)", session.connection.device_id)
                return
            await asyncio.sleep(0.1)

    async def _wait_for_floor(self, session: DeviceSession, text: str, woke: bool,
                              arrived: float) -> None:
        """Wait for the floor, then take the turn. For the first ECHO_S it
        says nothing: the same words may yet arrive from the room that holds
        the floor (its copy was still in Whisper), and an echo is dropped
        without a word. Only then: "One moment, sir."
        """
        said = False
        while time.monotonic() - arrived < FLOOR_WAIT_S:
            if self.sessions.get(session.connection.device_id) is not session:
                return  # it went away
            if self._echo(session, text, arrived):
                log.info("%s: %r dropped, the room with the floor said it too",
                         session.connection.device_id, text)
                return
            if self.link.floor_free:
                self._give_floor(session)
                await self._admit(session, text, woke=woke, deferred=True)
                return
            if not said and not session.whole and time.monotonic() - arrived >= self._quiet_s():
                # (A text room hears only its final answer: no aside for it.)
                await self._say_to(session, ONE_MOMENT)
                said = True
            await asyncio.sleep(0.2)
        log.info("%s gave up waiting for the floor: %r", session.connection.device_id, text)

    async def _say_to(self, session: DeviceSession, line: str) -> None:
        """A line for a room that does not hold the floor: text, and speech if
        it asked for speech and the voder is up. Not part of the conversation:
        its playbackDone is ignored (`_control`)."""
        connection = session.connection
        await connection.send(P.text(line))
        voder = self.link.voder
        if not connection.speech_on or not getattr(voder, "available", False):
            return
        try:
            out = await asyncio.to_thread(voder.speak_or_none, line)
        except Exception as exc:  # noqa: BLE001 — a courtesy line, never a reason to drop the turn
            log.warning("could not say %r to %s: %s", line, connection.device_id, exc)
            return
        if out is not None:
            pcm, rate = out
            self._aside_seq += 1
            await connection.send(
                P.speech(f"a{self._aside_seq}", 0, line, P.encode_pcm(pcm), rate, True)
            )

    # -- a text turn from Home Assistant (M10 part B) -----------------------

    def _text_session(self, device_id: str) -> DeviceSession:
        """The room a /converse caller is: made on its first call and kept,
        as an edge's session is while it is connected. ALWAYS, because Home
        Assistant only sends what followed the wake word."""
        session = self.sessions.get(device_id)
        if session is not None and session.whole:
            return session
        if session is not None or device_id in self.tokens or self.paired.get(device_id):
            # A real edge's name: its memory and its turns are not a caller's to take.
            raise ValueError(f"{device_id} is an edge's device id")
        session = DeviceSession(
            connection=TextConnection(device_id, late=lambda line: self._late_line(device_id, line)),
            mode=Mode.ALWAYS,
            previous_mode=None,
            window=HoldWindow(0),
            whole=True,
            turn_lock=asyncio.Lock(),
        )
        self.sessions[device_id] = session
        log.info("%s: a text room (Home Assistant), from now on", device_id)
        return session

    async def converse(self, text: str, *, device_id: str = CONVERSE_DEVICE,
                       conversation_id: str | None = None,
                       timeout_s: float | None = None) -> dict:
        """One turn of the real orchestrator, from text, as ``device_id``;
        what JARVIS said in it comes back as ``speech``.

        It takes the floor as any room does: during another room's
        conversation it waits ("One moment, sir." first), and the same request
        heard by another device in the room is answered there and comes back
        empty here. ``continue_conversation`` when the turn ended in a
        question: Home Assistant then reopens the mic without the wake word,
        and the answer is the next call. A turn still running at
        ``timeout_s`` answers ``HOLDING``; what it says later goes to
        ``late_lines`` (M10 part D: said on the Voice PE). No thread: it
        waits on the event loop.
        """
        session = self._text_session(device_id)
        limit = CONVERSE_TIMEOUT_S if timeout_s is None else timeout_s
        loop = asyncio.get_running_loop()
        async with session.turn_lock:
            connection: TextConnection = session.connection
            connection.lines = []
            took_before = self.link._took
            started = loop.time()
            try:
                self.link.bind_loop(loop)
                outcome = await self._admit(session, text)
                if outcome == "dropped":
                    log.info("%s: %r is being answered by another device", device_id, text)
                else:
                    while loop.time() - started < limit:
                        if self.link.turn_over(device_id, took_before):
                            break
                        if outcome == "waiting" and (session.waiting is None or session.waiting.done()) \
                                and self.link._took == took_before and not self._holds_floor(session):
                            break  # gave up waiting, or was an echo after all
                        await asyncio.sleep(0.05)
                    else:
                        if self.link._took == took_before and session.waiting is not None \
                                and not session.waiting.done():
                            # Still waiting for the floor. Home Assistant stops
                            # listening now, so nobody would hear it run later.
                            session.waiting.cancel()
                            connection.lines.append(BUSY)
                        elif not connection.lines:
                            connection.lines.append(HOLDING)
                lines = list(connection.lines)
            finally:
                connection.lines = None
        speech = " ".join(lines)
        log.info("%s: %r -> %r (%.1f s)", device_id, text, speech[:120], loop.time() - started)
        return {
            "speech": speech,
            "continue_conversation": bool(lines) and lines[-1].rstrip().endswith("?"),
            "conversation_id": conversation_id,
        }

    def _late_line(self, device_id: str, line: str) -> None:
        """A text room heard from JARVIS after its answer went back (M10
        part D, known issue #24). Gathered for ``LATE_GATHER_S``, so a notice
        of two sentences is one announcement, then handed to ``late_lines``
        (the announcer: said on the Voice PE). No announcer: logged."""
        if self.late_lines is None:
            log.info("%s: said after its /converse answer, not delivered: %r", device_id, line[:120])
            return
        self._late.setdefault(device_id, []).append(line)
        task = self._late_tasks.get(device_id)
        if task is None or task.done():
            self._late_tasks[device_id] = asyncio.ensure_future(self._deliver_late(device_id))

    async def _deliver_late(self, device_id: str) -> None:
        await asyncio.sleep(LATE_GATHER_S)
        text = " ".join(self._late.pop(device_id, []))
        if not text:
            return
        log.info("%s: said after its /converse answer, announcing: %r", device_id, text[:120])
        try:
            await self.late_lines(device_id, text)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s: could not announce a late line: %s", device_id, exc)

    # -- where the owner is, and announcing there (M11 part D) ------------

    @staticmethod
    def _now() -> float:
        return time.monotonic()

    def rooms(self) -> list[str]:
        """The connected devices that are rooms: not push-to-talk, which is
        something carried (the watch), not somewhere."""
        return [d for d, s in self.sessions.items() if s.mode != Mode.PUSHTOTALK]

    def _keeps_wake(self, session: DeviceSession, text: str) -> bool:
        """One "Hey Jarvis" the Voice PE heard too, and this room keeps it: the
        owner last spoke here (or chose it), or is choosing a room now. Before
        2026-12-30 the Voice PE always took it, so the laptop never could."""
        from jarvis.core.orchestrator import _room_asked
        return self.owner_room() == session.connection.device_id or _room_asked(text) is not None

    def choose_room(self, room: str, here: str | None) -> str | None:
        """The owner chose a room ("switch to the laptop"): it is the room they
        are in from now on. ``room`` as said ("here", "laptop", "living room",
        "bedroom", "voice pe"); ``here`` the device it was said to. The name to
        say back, or None when no such room is connected."""
        rooms = self.rooms()
        whole = [d for d in rooms if self.sessions[d].whole]
        edges = [d for d in rooms if not self.sessions[d].whole]
        if room == "here":
            chosen = here if here in rooms else None
        elif room in ("voice pe", "bedroom"):
            chosen = next(iter(whole), None)
        else:
            squashed = room.replace(" ", "")
            chosen = next((d for d in edges if squashed in d.replace("-", "").replace("_", "")), None)
            if chosen is None and room in ("laptop", "computer", "living room"):
                chosen = next(iter(edges), None)
        if chosen is None:
            return None
        self._heard[chosen] = self._now() + 0.001
        log.info("the owner chose the room: %s", chosen)
        return self._room_name(chosen)

    def _room_name(self, device_id: str) -> str:
        session = self.sessions.get(device_id)
        if session is not None and session.whole:
            return "Voice PE"
        return re.sub(r"(?<=[a-z])(room)$", r" \1", device_id.replace("-", " ").replace("_", " "))

    def owner_room(self) -> str | None:
        """The room last spoken to, if that was within ``ROOM_STALE_S`` and it
        is still connected. None: nobody knows."""
        now, rooms = self._now(), set(self.rooms())
        heard = [(t, d) for d, t in self._heard.items() if d in rooms and now - t < ROOM_STALE_S]
        return max(heard)[1] if heard else None

    def _room_session(self, device_id: str) -> DeviceSession | None:
        session = self.sessions.get(device_id)
        if session is None or session.mode == Mode.PUSHTOTALK:
            return None
        return session

    async def announce_in(self, device_id: str, text: str) -> bool:
        """Say an announcement on that room's own edge, then hear the answer
        without the name. False (said nowhere) when it is not connected,
        cannot speak, or is in a conversation: the caller uses a speaker."""
        session = self._room_session(device_id)
        voder = self.link.voder
        if session is None or not session.connection.speech_on \
                or not getattr(voder, "available", False):
            return False
        if self._holds_floor(session) and not self.link.floor_free:
            return False  # JARVIS is talking to this room already
        try:
            out = await asyncio.to_thread(voder.speak_or_none, text)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not announce in %s: %s", device_id, exc)
            return False
        if out is None:
            return False
        pcm, rate = out
        connection = session.connection
        self._note_announced(session, text)
        self._aside_seq += 1
        await connection.send(P.text(text))
        await connection.send(P.speech(f"a{self._aside_seq}", 0, text, P.encode_pcm(pcm), rate, True))
        await self._listen(session, FOLLOW_UP_S, after_s=len(pcm) / max(1, rate))
        log.info("announced in %s: %r", device_id, text[:80])
        return True

    def speaking_in(self, device_id: str, text: str) -> None:
        """The room's own speaker (the Nest) is about to say ``text``. Until
        ``listen_in`` the room's window is shut: an earlier announcement's
        window must not take this one, heard by the room's mic, for an
        answer. And the text is kept, to know it if it is heard anyway."""
        session = self._room_session(device_id)
        if session is None:
            return
        session.follow_up_until = float("-inf")
        self._note_announced(session, text)

    def _note_announced(self, session: DeviceSession, text: str) -> None:
        now = self._now()
        session.announced = [(t, at) for t, at in session.announced
                             if now - at < ANNOUNCED_KEEP_S]
        session.announced.append((text, now))

    def _following_up(self, session: DeviceSession, text: str) -> bool:
        """The follow-up window is open, and this is not the announcement
        itself heard back."""
        if self._now() >= session.follow_up_until:
            return False
        for said, _ in session.announced:
            if is_echo(text, said):
                log.info("heard the announcement back on %s, not an answer: %r",
                         session.connection.device_id, text)
                return False
        return True

    async def listen_in(self, device_id: str, seconds: float = FOLLOW_UP_S) -> bool:
        """The announcement was said on the room's speaker (the Nest): open
        the room's edge for the answer."""
        session = self._room_session(device_id)
        if session is None:
            return False
        await self._listen(session, seconds)
        return True

    async def _listen(self, session: DeviceSession, seconds: float, *, after_s: float = 0.0) -> None:
        # The brain's side of the window allows for the line still playing
        # and the answer's transcription; the edge opens its own gate only
        # once the line has played.
        session.follow_up_until = self._now() + after_s + seconds + 2.0
        await session.connection.send(P.event("listen", {"seconds": seconds}))

    async def _hold_loop(self, session: DeviceSession) -> None:
        """One timer per connection: wait exactly as long as the window says it
        has left, and release what is held when it runs out."""
        while True:
            due = session.window.due_in()
            if due is None:
                await session.wake.wait()
                session.wake.clear()
                continue
            if due > 0:
                try:
                    await asyncio.wait_for(session.wake.wait(), timeout=due)
                except asyncio.TimeoutError:
                    pass
                session.wake.clear()
                continue
            heard_at = session.window.first_at
            text = session.window.release()
            self.link.set_holding(False)
            if text:
                log.info("utterance -> %r (held %.1f s)", text,
                         time.monotonic() - heard_at if heard_at is not None else 0.0)
                self.link.submit(text, heard_at=heard_at)
                await session.connection.send(
                    P.state("thinking", session.mode, session.connection.mic_on)
                )

    # -- listening -----------------------------------------------------

    async def serve(self):
        """Start listening. Returns the ``websockets`` server object."""
        import websockets

        context = build_ssl_context(self.config)
        server = await websockets.serve(
            self.handle,
            self.config.server.host,
            self.config.server.port,
            process_request=self.process_request,
            ssl=context,
            max_size=self.config.server.max_size,
            ping_interval=self.config.server.ping_interval_s,
            ping_timeout=self.config.server.ping_interval_s,
        )
        scheme = "wss" if context else "ws"
        log.info(
            "listening on %s://%s:%d", scheme, self.config.server.host, self.config.server.port
        )
        return server
