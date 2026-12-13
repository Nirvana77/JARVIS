"""M11 part C: one brain, several rooms (PRD/milestone-11-jarvis-in-every-room.md).

Before this the brain refused a second device ("another device is connected"):
the watch and the living-room laptop could not both be connected, and the
refused one reconnected for ever. Now every edge stays connected and **one of
them holds the floor**: the conversation and its answers are that device's.

- The floor is free when JARVIS is in standby with nothing queued; whoever
  speaks to him then takes it.
- A device that speaks while another holds it hears "One moment, sir." and
  its turn runs when the floor comes free.
- The same words heard by two rooms (one "Hey Jarvis" through an open door)
  are one turn: an utterance from another device within ``ECHO_S`` of the
  floor changing hands is dropped.
- A device that does not hold the floor cannot disturb the one that does:
  its `speaking`, `interrupt` and `playbackDone` touch only itself.
- Edge tools go to the device that declared them, so the watch still gets
  its notifications with the laptop connected.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from dataclasses import replace

import numpy as np

from jarvis.remote import protocol as P
from jarvis.remote.server import ECHO_S, ONE_MOMENT
from tests.remote_harness import Brain, FakeEdge, FakeTranscriber, make_config

WATCH, WATCH_TOKEN = "watch", "w-s3cret"
ROOM, ROOM_TOKEN = "livingroom", "l-s3cret"

NOTIFY = {
    "name": "notify",
    "description": "Show a notification on the watch",
    "examples": [],
    "params": {"text": {"type": "text", "required": True}},
}


def run(coro):
    return asyncio.run(coro)


def config(tmp_path, **kw):
    return replace(make_config(tmp_path, **kw), edge_tokens={WATCH: WATCH_TOKEN, ROOM: ROOM_TOKEN})


@contextlib.asynccontextmanager
async def device(brain, device_id, token, tools=None):
    import websockets

    async with websockets.connect(brain.url) as ws:
        edge = FakeEdge(ws)
        msg = P.hello(token, device_id)
        if tools is not None:
            msg["tools"] = tools
        await edge.send(msg)
        await edge.expect("ready")
        await edge.send(P.control(P.CONTROL.SET_SPEECH, on=True, sample_rate=16000))
        await edge.expect("ready")
        yield edge


async def speech_of(edge, timeout=6.0):
    """Wait for an answer and say it finished playing, as a real edge does."""
    msg = await edge.expect("speech", timeout=timeout)
    while not msg.get("final"):
        msg = await edge.expect("speech", timeout=timeout)
    await edge.send(P.control(P.CONTROL.PLAYBACK_DONE, id=msg["id"]))
    return msg


async def until_standby(brain, timeout=8.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        await asyncio.sleep(0.05)
        if brain.orchestrator.standby and not brain.link.conversation:
            return
    raise AssertionError("the brain never went back to standby")


def texts(edge):
    return [m.get("text") for m in edge.received if m["type"] == "text"]


# -- connecting ------------------------------------------------------------


def test_a_second_device_is_welcome_not_refused(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN), device(brain, ROOM, ROOM_TOKEN) as room:
                assert set(brain.server.sessions) == {WATCH, ROOM}
                closed = [m for m in await room.quiet(0.4) if m["type"] == "error"]
                assert closed == []
                # The first to connect holds the floor until somebody speaks.
                assert brain.link.connected_device_id == WATCH
        finally:
            await brain.stop()

    run(scenario())


def test_the_room_that_speaks_takes_the_free_floor_and_gets_the_answer(tmp_path):
    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Jarvis, search black holes")
        ).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN) as watch, device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say()
                await speech_of(room)
                assert brain.link.connected_device_id == ROOM
                assert brain.link.device_id == ROOM, "its memory, its turn"
                assert [c[0] for c in brain.registry.calls] == ["search"]
                assert [m for m in await watch.quiet(0.3) if m["type"] == "speech"] == []
        finally:
            await brain.stop()

    run(scenario())


def test_a_room_that_speaks_mid_conversation_waits_its_turn(tmp_path):
    async def scenario():
        brain = await Brain(
            config(tmp_path, follow_up_s=4.0),
            transcriber=FakeTranscriber("Jarvis, search black holes", "Jarvis, open github"),
        ).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN) as watch, device(brain, ROOM, ROOM_TOKEN) as room:
                await watch.say()
                await speech_of(watch)
                # The watch plays "Standing by" when its window closes, and
                # says so, as a real edge does.
                standby_line = asyncio.ensure_future(speech_of(watch, timeout=15))
                await room.say()  # the watch's follow-up window is still open
                await room.expect("heard")
                moment = await room.expect("text", timeout=ECHO_S + 2)
                assert "one moment" in moment["text"].lower()
                assert [c[0] for c in brain.registry.calls] == ["search"], "not yet"
                aside = await speech_of(room)  # "One moment, sir." is spoken too
                assert aside["text"] == ONE_MOMENT
                await speech_of(room, timeout=15)  # the answer, after the watch's session ends
                assert [c[0] for c in brain.registry.calls] == ["search", "open_app"]
                assert brain.link.connected_device_id == ROOM
                await standby_line
        finally:
            await brain.stop()

    run(scenario())


def test_the_same_words_heard_in_two_rooms_are_one_turn(tmp_path):
    """Whichever copy the brain admits first is the turn (here, by the luck
    of two sockets, either room's); the other is dropped without a word,
    not even "One moment"."""
    async def scenario():
        brain = await Brain(
            config(tmp_path),
            transcriber=FakeTranscriber("Jarvis, search black holes", "Jarvis, search black holes"),
        ).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN) as watch, device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say()
                await watch.say()  # the same "Hey Jarvis", heard through the door
                answers = await asyncio.gather(
                    speech_of(room, timeout=ECHO_S + 2), speech_of(watch, timeout=ECHO_S + 2),
                    return_exceptions=True,
                )
                said = [a["text"] for a in answers if isinstance(a, dict)]
                assert len(said) == 1 and said[0] != ONE_MOMENT, said
                assert [c[0] for c in brain.registry.calls] == ["search"]
        finally:
            await brain.stop()

    run(scenario())


def test_a_room_without_the_floor_cannot_interrupt_the_one_that_has_it(tmp_path):
    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Jarvis, search black holes")
        ).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN) as watch, device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say()
                first = await room.expect("speech")
                await watch.send(P.interrupt())
                await watch.send(P.speaking(True))
                await watch.send(P.control(P.CONTROL.PLAYBACK_DONE, id=first["id"]))
                await asyncio.sleep(0.2)
                assert not brain.link._interrupted.is_set()
                assert brain.link._playing == first["id"], "the watch's playbackDone is not the room's"
                await room.send(P.control(P.CONTROL.PLAYBACK_DONE, id=first["id"]))
                await watch.send(P.speaking(False))
        finally:
            await brain.stop()

    run(scenario())


def test_when_the_holder_leaves_another_room_can_take_the_floor(tmp_path):
    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Jarvis, open github")
        ).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN) as watch:
                async with device(brain, ROOM, ROOM_TOKEN):
                    assert brain.link.connected_device_id == ROOM or brain.link.connected_device_id == WATCH
                await asyncio.sleep(0.3)
                assert set(brain.server.sessions) == {WATCH}
                await watch.say()
                await speech_of(watch)
                assert brain.link.connected_device_id == WATCH
                assert [c[0] for c in brain.registry.calls] == ["open_app"]
        finally:
            await brain.stop()

    run(scenario())


def test_the_holder_leaving_does_not_strand_the_room_still_there(tmp_path):
    """The watch held the floor (first to connect) and goes away: the laptop,
    still connected, must be able to talk to JARVIS without reconnecting."""
    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Jarvis, open github")
        ).start()
        try:
            watch_cm = device(brain, WATCH, WATCH_TOKEN)
            await watch_cm.__aenter__()  # first in: it holds the floor
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                assert brain.link.connected_device_id == WATCH
                await watch_cm.__aexit__(None, None, None)  # and leaves
                await asyncio.sleep(0.3)
                await room.say()
                await speech_of(room)
                assert [c[0] for c in brain.registry.calls] == ["open_app"]
                assert brain.link.connected_device_id == ROOM
        finally:
            await brain.stop()

    run(scenario())


def test_the_same_device_reconnecting_still_replaces_its_old_socket(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as old:
                async with device(brain, ROOM, ROOM_TOKEN):
                    await asyncio.sleep(0.2)
                    assert old.ws.close_code is not None or old.ws.state.name in ("CLOSING", "CLOSED")
                    assert list(brain.server.sessions) == [ROOM]
        finally:
            await brain.stop()

    run(scenario())


# -- tools go to the device that has them ------------------------------------


def test_notify_goes_to_the_watch_even_with_the_laptop_connected_first(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room, device(
                brain, WATCH, WATCH_TOKEN, tools=[NOTIFY]
            ) as watch:
                task = asyncio.ensure_future(brain.server.notify("Your build finished, sir."))
                call = await watch.expect("call", timeout=3)
                assert call["tool"] == "notify"
                await watch.send(P.result(call["id"], True))
                assert await task == "sent"
                assert [m for m in room.received if m["type"] == "call"] == []
        finally:
            await brain.stop()

    run(scenario())


def test_an_edge_tool_goes_to_the_device_that_declared_it(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN), device(
                brain, WATCH, WATCH_TOKEN, tools=[NOTIFY]
            ) as watch:
                task = asyncio.ensure_future(brain.server.call_tool("notify", {"text": "hi"}))
                call = await watch.expect("call", timeout=3)
                await watch.send(P.result(call["id"], True))
                assert (await task).status == "ok"
                assert (await brain.server.call_tool("set_timer", {})).status == "unsupported"
        finally:
            await brain.stop()

    run(scenario())


# -- threads -----------------------------------------------------------------


def test_rooms_coming_and_going_leave_no_threads(tmp_path):
    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber(*["Jarvis, open github"] * 3)
        ).start()
        try:
            for _ in range(3):
                async with device(brain, WATCH, WATCH_TOKEN), device(brain, ROOM, ROOM_TOKEN) as room:
                    await room.say()
                    await speech_of(room)
                await asyncio.sleep(0.2)
        finally:
            await brain.stop()

    run(scenario())  # warm-up: the executor's threads are created once
    before = len(threading.enumerate())
    run(scenario())
    assert len(threading.enumerate()) <= before


# -- the watch is optional, and no room takes the others down ----------------


def test_a_device_joining_mid_conversation_is_not_told_to_power_down(tmp_path):
    """`standby` is what a battery edge (the watch) powers down on. A device
    that connects while another room holds the floor must hear `idle`, or the
    watch would switch itself off the moment it woke up."""
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN), device(brain, WATCH, WATCH_TOKEN) as watch:
                states = [m["value"] for m in watch.received if m["type"] == "state"]
                assert states and "standby" not in states, states
        finally:
            await brain.stop()

    run(scenario())


def test_when_the_watch_leaves_the_room_still_connected_gets_the_floor(tmp_path):
    """The watch held the floor and powered down: the laptop, which is always
    on, becomes the device JARVIS speaks to (a background job's line goes
    there) without having to say anything first."""
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            watch_cm = device(brain, WATCH, WATCH_TOKEN)
            await watch_cm.__aenter__()
            async with device(brain, ROOM, ROOM_TOKEN):
                assert brain.link.connected_device_id == WATCH
                await watch_cm.__aexit__(None, None, None)
                for _ in range(40):
                    await asyncio.sleep(0.05)
                    if brain.link.connected_device_id == ROOM:
                        break
                assert brain.link.connected_device_id == ROOM
        finally:
            await brain.stop()

    run(scenario())


def test_the_holder_vanishing_mid_turn_does_not_strand_a_waiting_room(tmp_path):
    """The watch is mid-conversation and drops off (battery, out of range):
    the turn it was in ends, and the laptop that was waiting gets its turn."""
    async def scenario():
        brain = await Brain(
            config(tmp_path, follow_up_s=4.0),
            transcriber=FakeTranscriber("Jarvis, search black holes", "Jarvis, open github"),
        ).start()
        try:
            watch_cm = device(brain, WATCH, WATCH_TOKEN)
            watch = await watch_cm.__aenter__()
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await watch.say()
                await speech_of(watch)
                await room.say()  # waits: the watch's follow-up window is open
                await room.expect("heard")
                await asyncio.sleep(0.3)
                await watch_cm.__aexit__(None, None, None)  # the watch powers down
                for _ in range(3):
                    msg = await speech_of(room, timeout=10)
                    if msg["text"] != ONE_MOMENT:
                        break
                assert [c[0] for c in brain.registry.calls] == ["search", "open_app"]
        finally:
            await brain.stop()

    run(scenario())


def test_a_waiting_room_still_gets_its_turn_when_the_voder_fails(tmp_path):
    """'One moment, sir.' is a courtesy: if it cannot be spoken, the request
    behind it must still be answered."""
    async def scenario():
        brain = await Brain(
            config(tmp_path, follow_up_s=3.0),
            transcriber=FakeTranscriber("Jarvis, search black holes", "Jarvis, open github"),
        ).start()

        real = brain.link.voder.speak_or_none

        def broken(text, *a, **k):
            # Only the courtesy line fails, and by raising: `_say_to` must
            # not let that take the request with it. (The conversation's own
            # lines go through `speak_or_none`'s contract, which never raises.)
            if text == ONE_MOMENT:
                raise ConnectionError("voder down")
            return real(text, *a, **k)

        try:
            async with device(brain, WATCH, WATCH_TOKEN) as watch, device(brain, ROOM, ROOM_TOKEN) as room:
                await watch.say()
                await speech_of(watch)
                standby_line = asyncio.ensure_future(speech_of(watch, timeout=15))
                brain.link.voder.speak_or_none = broken  # from here on
                await room.say()
                await room.expect("heard")
                await room.expect("text", timeout=ECHO_S + 2)  # the line as text, at least
                for _ in range(40):
                    await asyncio.sleep(0.25)
                    if len(brain.registry.calls) == 2:
                        break
                assert [c[0] for c in brain.registry.calls] == ["search", "open_app"]
                standby_line.cancel()
        finally:
            await brain.stop()

    run(scenario())
