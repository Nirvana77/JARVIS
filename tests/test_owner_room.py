"""2026-12-30, the TV job: Edith's questions stuck in the bedroom, the laptop
never chosen, and "Tell Edith, yes." not understood.

- "Tell Edith, yes.", "Tell Edith. To send the code.", "Respond to Edith with
  …" and "What is the Edith doing?" are for Edith, punctuation and all.
- Edith's questions and words are said in the room the owner last spoke in,
  not the room the job was asked from (known issue #26).
- "Switch to the laptop" / "switch to this room" / "I'm in the living room"
  choose the room; and the room last spoken in keeps a "Hey Jarvis" that the
  laptop and the Voice PE both heard, instead of the Voice PE always taking it.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.core.orchestrator import _helper_asked, _progress_asked, _room_asked
from tests.remote_harness import Brain, FakeTranscriber
from tests.test_converse import config
from tests.test_rooms import ROOM, ROOM_TOKEN, device, speech_of
from jarvis.remote.server import CONVERSE_DEVICE


# -- what is said to Edith -------------------------------------------------------------------------

@pytest.mark.parametrize("text,kind,body", [
    ("Tell Edith, yes.", "message", "yes"),
    ("Tell Edith yes", "message", "yes"),
    ("Tell Edith. To send the code to TV.", "task", "send the code to TV"),
    ("Respond to Edith with yes", "message", "yes"),
    ("Respond to Edith's question with sure. The TV is on now.", "message", "sure. The TV is on now"),
    ("Reply to Edith: no", "message", "no"),
    ("Answer Edith, go ahead", "message", "go ahead"),
])
def test_answers_for_edith_are_understood(text, kind, body):
    assert _helper_asked(text, "Edith") == (kind, body)


@pytest.mark.parametrize("text", ["tell Edith", "respond to Edith", "tell Edith, hmm"])
def test_too_little_is_still_nothing(text):
    assert _helper_asked(text, "Edith") is None


def test_the_edith_is_edith():
    assert _progress_asked("What is the Edith doing?", "Edith")


# -- choosing the room ------------------------------------------------------------------------------

@pytest.mark.parametrize("text,room", [
    ("Switch to the laptop.", "laptop"),
    ("Switch to this room.", "here"),
    ("Switch the mic to this room.", "here"),
    ("I am in this room.", "here"),
    ("I'm in the living room", "living room"),
    ("Hey Jarvis, talk to me here", "here"),
    ("switch over to the Voice PE", "voice pe"),
    ("use the bedroom", "bedroom"),
])
def test_the_ways_of_choosing_a_room(text, room):
    assert _room_asked(text) == room


@pytest.mark.parametrize("text", ["switch off the lights", "switch to the next song",
                                  "turn on the living room light", "I am in the mood for music"])
def test_other_sentences_choose_no_room(text):
    assert _room_asked(text) is None


async def said_on(room, timeout=3.0):
    """Every sentence of one answer, as the edge got them."""
    from jarvis.remote import protocol as P
    parts = []
    while True:
        msg = await room.expect("speech", timeout=timeout)
        parts.append(msg["text"])
        if msg.get("final"):
            await room.send(P.control(P.CONTROL.PLAYBACK_DONE, id=msg["id"]))
            return " ".join(parts)


def run(coro):
    return asyncio.run(coro)


def test_switch_to_the_laptop_is_answered_on_the_laptop_at_once(tmp_path):
    """The Voice PE is awake too (it heard the same "Hey Jarvis"): before, the
    laptop's copy waited ONE_WAKE_S for it and was dropped."""
    async def scenario():
        brain = await Brain(config(tmp_path), transcriber=FakeTranscriber(
            "Hey Jarvis, switch to the laptop", "Hey Jarvis, search black holes")).start()
        brain.server.satellite_awake = lambda: True
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await room.expect("heard")
                said = await said_on(room)
                assert "living room" in said.lower()
                assert brain.server.owner_room() == ROOM
                # the next "Hey Jarvis" both heard: this room keeps it
                await asyncio.sleep(0.5)
                await room.say(woke=True)
                await room.expect("heard")
                await speech_of(room, timeout=3)
                out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=5)
                assert out["speech"] == "", "the Voice PE's copy is not answered again"
                assert [c[0] for c in brain.registry.calls] == ["search"], "one turn"
        finally:
            await brain.stop()

    run(scenario())


def test_switch_to_the_voice_pe_from_the_laptop(tmp_path, monkeypatch):
    import jarvis.remote.server as server_mod
    monkeypatch.setattr(server_mod, "ONE_WAKE_S", 0.2)   # a later request, not the same one

    async def scenario():
        brain = await Brain(config(tmp_path), transcriber=FakeTranscriber(
            "Hey Jarvis, switch to the Voice PE")).start()
        try:
            await brain.server.converse("what time is it", device_id=CONVERSE_DEVICE,
                                        conversation_id=None, timeout_s=5)
            await asyncio.sleep(2.5)   # past ECHO_S: a new request, not an echo
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await room.expect("heard")
                said = await said_on(room)
                assert "voice pe" in said.lower()
                assert brain.server.owner_room() == CONVERSE_DEVICE
        finally:
            await brain.stop()

    run(scenario())


# -- Edith follows the owner ------------------------------------------------------------------------

class Rooms:
    def __init__(self, room):
        self.room = room

    def owner_room(self):
        return self.room


def test_a_line_of_edith_s_goes_to_the_owner_s_room():
    from jarvis.core.orchestrator import Orchestrator, owner_origin

    o = Orchestrator.__new__(Orchestrator)
    o.tts = type("T", (), {"connected_device_id": ROOM})()
    o.rooms = Rooms(ROOM)
    origin = owner_origin(CONVERSE_DEVICE)   # the job was asked on the Voice PE
    assert o._here(origin), "the owner is in the living room now"
    o.tts.connected_device_id = CONVERSE_DEVICE
    assert not o._here(origin)
    o.rooms = Rooms(None)                     # nobody knows where the owner is
    assert o._here(origin), "then the room it was asked from"
    o.rooms = None
    assert o._here(origin)
    assert o._where(origin) == CONVERSE_DEVICE
