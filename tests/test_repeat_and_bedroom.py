"""2026-12-19, the owner in the bedroom.

At 08:14 JARVIS announced a security story, and "Repeat that." on the Voice
PE went to the reasoner twice ("I'm afraid I didn't catch that, sir."): there
was no "repeat that", and an announcement was not anywhere a turn could find
it. "Hey Jarvis, repeat that" then woke the laptop beside the Voice PE as well,
and the laptop, being quicker, took it.

- "repeat that" (and its other wordings) is caught before the classifier and
  says again the last thing JARVIS said: this room's last answer, or the last
  announcement, whichever came later.
- When one "Hey Jarvis" wakes both, the Voice PE answers: the brain asks Home
  Assistant whether a satellite is awake, and if it is, the laptop's copy
  waits for the Voice PE's (and is dropped when it comes, or taken after all
  when it does not).
"""

from __future__ import annotations

import asyncio
import threading

import pytest

import jarvis.remote.server as server_mod
from jarvis.attention.announce import Announcer, satellite_probe
from jarvis.core.orchestrator import _repeat_asked
from jarvis.remote.server import CONVERSE_DEVICE
from tests.remote_harness import Brain, FakeTranscriber
from tests.test_attention import FakeHA, FakeVoder
from tests.test_autonomous_learning import setup
from tests.test_background_learning import rig  # noqa: F401 — `rig` is a fixture
from tests.test_converse import config, until_idle
from tests.test_rooms import ROOM, ROOM_TOKEN, device, speech_of

VPE = "assist_satellite.home_assistant_voice_094ce6_assist_satellite"
ANNOUNCED = "Sir, a high security story affects k3s nodes."


# -- "repeat that" --------------------------------------------------------------------------------

def test_the_ways_of_asking_to_hear_it_again():
    for text in ("Repeat that.", "repeat that", "Hey Jarvis. Repeat that.", "Jarvis, repeat that please",
                 "say that again", "Could you say that again?", "can you repeat that", "repeat it",
                 "repeat yourself", "what did you say?", "What did you just say?", "come again?",
                 "pardon?", "sorry, come again", "repeat the last announcement", "repeat"):
        assert _repeat_asked(text), text
    for text in ("repeat after me", "repeat the news", "say hello again", "set a repeating alarm",
                 "what did you say about the weather", "play that again", "search black holes"):
        assert not _repeat_asked(text), text


def _said(rig):
    return rig.voice.spoken


def test_repeat_says_the_last_answer_again(rig):
    o = setup(rig)

    async def go():
        await o._turn("search", "search black holes", 0.9)
        answer = _said(rig)[-1]
        await o._turn("remember", "Repeat that.", 0.4)
        return answer
    answer = asyncio.run(go())
    assert _said(rig)[-1] == answer
    assert [c[0] for c in rig.o.registry.calls].count("search") == 1, "not run again: said again"


def test_repeat_after_an_announcement_says_the_announcement(rig):
    o = setup(rig)

    async def go():
        await o._turn("search", "search black holes", 0.9)
        o.note_announced(ANNOUNCED)
        await o._turn("remember", "Repeat that.", 0.4)
    asyncio.run(go())
    assert _said(rig)[-1] == ANNOUNCED


def test_an_answer_after_the_announcement_is_the_later_one(rig):
    o = setup(rig)

    async def go():
        o.note_announced(ANNOUNCED)
        await o._turn("search", "search black holes", 0.9)
        answer = _said(rig)[-1]
        await o._turn("unknown", "say that again", 0.2)
        return answer
    answer = asyncio.run(go())
    assert _said(rig)[-1] == answer != ANNOUNCED


def test_another_room_s_answer_is_not_this_room_s_to_repeat(rig):
    o = setup(rig)

    async def go():
        rig.voice.device_id = "livingroom"
        await o._turn("search", "search black holes", 0.9)
        rig.voice.device_id = "voice-pe"
        await o._turn("remember", "Repeat that.", 0.4)
    asyncio.run(go())
    assert _said(rig)[-1] == "<repeat_nothing>"


def test_nothing_said_yet(rig):
    o = setup(rig)
    asyncio.run(o._turn("remember", "Repeat that.", 0.4))
    assert _said(rig)[-1] == "<repeat_nothing>"


def test_asking_what_it_said_twice_is_not_asking_again(rig):
    """"What did you say?" is a question; asked twice it must not be taken as
    "the last answer was wrong" (the retry path)."""
    o = setup(rig)

    async def go():
        await o._turn("search", "search black holes", 0.9)
        answer = _said(rig)[-1]
        await o._turn("unknown", "what did you say?", 0.2)
        await o._turn("unknown", "what did you say?", 0.2)
        return answer
    answer = asyncio.run(go())
    assert _said(rig)[-2:] == [answer, answer]
    assert o._previous.get("path") == "repeat"


# -- the announcer tells whoever listens what it said --------------------------------------------

def _announcer(tmp_path, ha):
    return Announcer(ha=ha, voder=FakeVoder(), audio_dir=tmp_path, public_url="http://b:30766",
                     speaker_entity="media_player.nest", volume=60)


def test_an_announcement_said_is_passed_on(tmp_path):
    heard = []
    a = _announcer(tmp_path, FakeHA())
    a.on_said = heard.append
    asyncio.run(a.say(ANNOUNCED))
    assert heard == [ANNOUNCED]


def test_an_announcement_said_nowhere_is_not(tmp_path):
    ha = FakeHA()
    ha.fail = True
    heard = []
    a = _announcer(tmp_path, ha)
    a.on_said = heard.append
    asyncio.run(a.say(ANNOUNCED))
    assert heard == []


# -- is a satellite awake? -----------------------------------------------------------------------

@pytest.mark.parametrize("state,awake", [
    ("listening", True), ("processing", True), ("idle", False), ("responding", False),
    (None, False), ("unavailable", False),
])
def test_a_satellite_is_awake_while_it_listens_or_works(state, awake):
    ha = FakeHA(**{VPE: state})
    probe = satellite_probe(ha, {"voice-pe": VPE, "livingroom": "media_player.nest"})
    assert probe() is awake


def test_no_satellite_no_probe():
    assert satellite_probe(FakeHA(), {"livingroom": "media_player.nest"}) is None
    assert satellite_probe(None, {"voice-pe": VPE}) is None


def test_the_probe_asks_only_the_satellites():
    ha = FakeHA(**{VPE: "idle"})
    asked = []
    real = ha.state
    ha.state = lambda e: asked.append(e) or real(e)
    satellite_probe(ha, {"voice-pe": VPE, "livingroom": "media_player.nest"})()
    assert asked == [VPE]


# -- one "Hey Jarvis", the laptop and the Voice PE: the Voice PE answers -------------------------

def run(coro):
    return asyncio.run(coro)


def test_while_the_voice_pe_is_awake_its_copy_is_the_one_answered(tmp_path):
    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Hey Jarvis, search black holes"),
        ).start()
        brain.server.satellite_awake = lambda: True
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)          # the laptop is quicker
                await room.expect("heard")
                await asyncio.sleep(1.0)
                out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=5)
                assert out["speech"] == "done:search", "said on the Voice PE"
                quiet = await room.quiet(1.0)
                assert [m for m in quiet if m["type"] in ("speech", "text")] == [], \
                    "the laptop says nothing"
                assert [c[0] for c in brain.registry.calls] == ["search"], "one turn"
        finally:
            await brain.stop()

    run(scenario())


def test_if_the_voice_pe_never_sends_it_the_laptop_answers_after_all(tmp_path, monkeypatch):
    monkeypatch.setattr(server_mod, "ONE_WAKE_S", 0.5)

    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Hey Jarvis, search black holes"),
        ).start()
        brain.server.satellite_awake = lambda: True
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await room.expect("heard")
                await speech_of(room, timeout=8)
                assert [c[0] for c in brain.registry.calls] == ["search"]
        finally:
            await brain.stop()

    run(scenario())


def test_with_the_voice_pe_idle_the_laptop_answers_at_once(tmp_path):
    asked = []

    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Hey Jarvis, search black holes"),
        ).start()
        brain.server.satellite_awake = lambda: asked.append(1) or False
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await room.expect("heard")
                await speech_of(room, timeout=3)
                assert [c[0] for c in brain.registry.calls] == ["search"]
        finally:
            await brain.stop()

    run(scenario())
    assert asked, "the probe was asked"


def test_a_probe_that_fails_is_taken_as_idle(tmp_path):
    def broken():
        raise ConnectionError("HA is down")

    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Hey Jarvis, search black holes"),
        ).start()
        brain.server.satellite_awake = broken
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await room.expect("heard")
                await speech_of(room, timeout=3)
        finally:
            await brain.stop()

    run(scenario())


def test_without_the_wake_word_the_probe_is_not_asked(tmp_path):
    """A reply in the laptop's own conversation, or "Jarvis, …" without the
    wake word firing: the Voice PE did not wake for that."""
    asked = []

    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Jarvis, search black holes"),
        ).start()
        brain.server.satellite_awake = lambda: asked.append(1) or True
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say()
                await speech_of(room, timeout=3)
        finally:
            await brain.stop()

    run(scenario())
    assert asked == []


def test_deferring_leaves_no_thread_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(server_mod, "ONE_WAKE_S", 0.5)
    before = set(threading.enumerate())

    async def scenario():
        brain = await Brain(
            config(tmp_path, follow_up_s=0.5), transcriber=FakeTranscriber("Hey Jarvis, search black holes"),
        ).start()
        brain.server.satellite_awake = lambda: True
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await speech_of(room, timeout=8)
                await speech_of(room, timeout=10)  # "Standing by", played as a real edge does
                await until_idle(brain)
        finally:
            await brain.stop()

    run(scenario())
    leaked = [t for t in set(threading.enumerate()) - before if t.is_alive()]
    assert leaked == [], leaked


def test_a_notice_said_after_the_answer_is_the_one_repeated(rig):
    """2026-12-24, the Voice PE: "A word from Edith, sir: …" came after "Very
    well, sir. I'll hand it to Edith.", and "Can you repeat that?" said the
    hand-over line again, as if it were handing it over a second time."""
    o = setup(rig)
    word = "A word from Edith, sir: I found your Desktop PC switch."

    async def go():
        await o._turn("search", "search black holes", 0.9)
        o._queue_notice(word)
        await o._safe_point()
        assert _said(rig)[-1] == word
        await o._turn("remember", "Can you repeat that?", 0.4)
    asyncio.run(go())
    assert _said(rig)[-1] == word
