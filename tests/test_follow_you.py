"""M11 part D: alerts follow you (PRD/milestone-11-jarvis-in-every-room.md § D).

- **The room** is the last edge you spoke to (an addressed turn), for
  ``ROOM_STALE_S``. A push-to-talk device (the watch) is carried, not a
  room, and a device that went away is no room either.
- **An announcement is said in that room**: on the room's own speaker when
  ``[home] room_speakers`` names one (the living room: the Nest), otherwise on
  the edge itself. No room known: the default speaker, as in M9. The bike
  alarm goes everywhere.
- **The follow-up**: after an announcement, that room's edge listens for a
  few seconds without the wake word, and the brain takes what it hears then
  as addressed. "Explain it" and "silence it" are the two things to say.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import replace

from jarvis.attention.announce import Announcer
from jarvis.remote import protocol as P
from jarvis.remote.addressing import Mode
from jarvis.remote.server import FOLLOW_UP_S, ROOM_STALE_S
from jarvis.remote.wakegate import LISTEN_MAX_S
from tests.remote_harness import Brain, FakeEdge, FakeNLU, FakeTranscriber, make_config
from tests.test_attention import FakeHA, FakeVoder, alert, make, story, webhook
from tests.test_edge_wake import Scorer, make_edge, make_gate

WATCH, WATCH_TOKEN = "watch", "w-s3cret"
ROOM, ROOM_TOKEN = "livingroom", "l-s3cret"
NEST = "media_player.living_room_speaker_2"


def run(coro):
    return asyncio.run(coro)


# -- the gate: the brain may open it for a moment --------------------------


def test_listen_opens_a_closed_gate_for_the_seconds_asked():
    gate, clock = make_gate()
    assert not gate.open
    gate.listen(6)
    assert gate.open
    clock.advance(5.9)
    assert gate.open
    clock.advance(0.2)
    assert not gate.open


def test_listen_is_capped_so_the_brain_cannot_open_a_room_for_long():
    gate, clock = make_gate()
    gate.listen(3600)
    clock.advance(LISTEN_MAX_S + 0.1)
    assert not gate.open


# -- the edge: "listen" from the brain ---------------------------------------


def test_listen_from_the_brain_opens_the_gate_and_chimes():
    async def scenario():
        edge = make_edge(Scorer())
        edge._speech = asyncio.Queue()
        await edge._handle(P.event("listen", {"seconds": 8}))
        assert edge.wake.open
        assert edge._speech.get_nowait().get("local") == "wake"

    run(scenario())


def test_listen_while_jarvis_is_still_speaking_waits_for_the_line_to_end():
    """The announcement on the edge itself: the listen event arrives while the
    line is still queued. Opening the gate then would spend the window on
    JARVIS's own voice (the mic is muted while it plays)."""
    async def scenario():
        edge = make_edge(Scorer())
        edge._speech = asyncio.Queue()
        edge._speech.put_nowait({"type": "speech", "id": "a1", "final": True})
        await edge._handle(P.event("listen", {"seconds": 8}))
        assert not edge.wake.open
        edge._speech.get_nowait()          # the player takes the line...
        edge._after_playback()             # ...and it has played
        assert edge.wake.open

    run(scenario())


def test_push_to_talk_ignores_listen():
    async def scenario():
        edge = make_edge(Scorer())
        edge.mode = "pushtotalk"
        await edge._handle(P.event("listen", {"seconds": 8}))
        assert not edge.wake.open

    run(scenario())


def test_an_edge_without_a_wake_word_takes_listen_in_its_stride():
    async def scenario():
        edge = make_edge(Scorer())
        edge.wake = None
        await edge._handle(P.event("listen", {"seconds": 8}))   # no error

    run(scenario())


# -- the brain: where the owner is, and saying it there ------------------------


def config(tmp_path, **kw):
    return replace(make_config(tmp_path, **kw), edge_tokens={WATCH: WATCH_TOKEN, ROOM: ROOM_TOKEN})


NLU = FakeNLU({
    "search black holes": ("search", 0.9),
    "explain it": ("explain_that", 0.9),
    # the Nest, heard back by the laptop (the echo tests): a real skill, so
    # admitting it would show up as a call
    "Security story about Microsoft Microsoft 365.": ("security_news", 0.9),
    "Security story about Microsoft Microsoft 365": ("security_news", 0.9),
    "a high security story about Microsoft": ("security_news", 0.9),
})


@contextlib.asynccontextmanager
async def device(brain, device_id, token):
    import websockets

    async with websockets.connect(brain.url) as ws:
        edge = FakeEdge(ws)
        await edge.send(P.hello(token, device_id))
        await edge.expect("ready")
        await edge.send(P.control(P.CONTROL.SET_SPEECH, on=True, sample_rate=16000))
        await edge.expect("ready")
        yield edge


async def answered(edge, timeout=6.0):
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
        if brain.orchestrator.standby and not brain.link.conversation and brain.link.floor_free:
            return
    raise AssertionError("the brain never went back to standby")


def test_no_room_is_known_until_somebody_speaks(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN):
                assert brain.server.owner_room() is None
        finally:
            await brain.stop()

    run(scenario())


def test_the_room_is_the_last_one_spoken_to_until_it_goes_stale(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("Jarvis, search black holes")).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN), device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say()
                await answered(room)
                assert brain.server.owner_room() == ROOM
                brain.server._heard[ROOM] -= ROOM_STALE_S + 1
                assert brain.server.owner_room() is None
        finally:
            await brain.stop()

    run(scenario())


def test_the_watch_in_push_to_talk_is_carried_not_a_room(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("Jarvis, search black holes")).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN):
                brain.server.sessions[WATCH].mode = Mode.PUSHTOTALK
                brain.server._heard[WATCH] = brain.server._now()
                assert brain.server.owner_room() is None
        finally:
            await brain.stop()

    run(scenario())


def test_a_room_that_went_away_is_no_longer_the_room(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("Jarvis, search black holes")).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN):
                async with device(brain, ROOM, ROOM_TOKEN) as room:
                    await room.say()
                    await answered(room)
                for _ in range(40):
                    if ROOM not in brain.server.sessions:
                        break
                    await asyncio.sleep(0.05)
                assert brain.server.owner_room() is None
        finally:
            await brain.stop()

    run(scenario())


def test_said_in_the_room_then_explain_it_needs_no_name(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("explain it")).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN), device(brain, ROOM, ROOM_TOKEN) as room:
                assert await brain.server.announce_in(ROOM, "Sir, an alert: worker-2 is not ready.")
                said = await room.expect("text")
                assert said["text"] == "Sir, an alert: worker-2 is not ready."
                await room.expect("speech")
                listen = await room.expect("event")
                assert listen["kind"] == "listen" and listen["data"]["seconds"] == FOLLOW_UP_S
                await room.say()                        # "explain it", no name
                await answered(room)
                assert [c[0] for c in brain.registry.calls] == ["explain_that"]
        finally:
            await brain.stop()

    run(scenario())


def test_after_the_follow_up_window_the_name_is_needed_again(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("explain it")).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await brain.server.announce_in(ROOM, "Sir, an alert.")
                brain.server.sessions[ROOM].follow_up_until = brain.server._now() - 0.1
                await room.say()
                await room.quiet(0.6)
                assert brain.registry.calls == []
        finally:
            await brain.stop()

    run(scenario())


def test_listen_in_opens_the_room_after_the_nest_said_it(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("explain it")).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                assert await brain.server.listen_in(ROOM)
                listen = await room.expect("event")
                assert listen["kind"] == "listen"
                assert not [m for m in room.received if m["type"] in ("text", "speech")], \
                    "the Nest said it: nothing is said on the laptop"
                await room.say()
                await answered(room)
                assert [c[0] for c in brain.registry.calls] == ["explain_that"]
        finally:
            await brain.stop()

    run(scenario())


MSFT = "Sir, a high security story about Microsoft: Microsoft 365 flaw enables brand spoofing in phishing."


def test_the_rooms_window_is_closed_while_its_speaker_talks(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("explain it")).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                assert await brain.server.listen_in(ROOM)
                await room.expect("event")
                brain.server.speaking_in(ROOM, MSFT)      # the next one starts
                await room.say()
                await room.quiet(0.6)
                assert brain.registry.calls == []
        finally:
            await brain.stop()

    run(scenario())


def test_the_announcement_heard_back_is_not_an_answer(tmp_path):
    """What the laptop heard of the Nest, word for word from the live log."""
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("Security story about Microsoft Microsoft 365.")).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                brain.server.speaking_in(ROOM, MSFT)
                assert await brain.server.listen_in(ROOM)
                await room.expect("event")
                await room.say()
                await room.quiet(0.6)
                assert brain.registry.calls == []
        finally:
            await brain.stop()

    run(scenario())


def test_an_answer_after_an_announcement_still_gets_through(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("explain it")).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                brain.server.speaking_in(ROOM, MSFT)
                assert await brain.server.listen_in(ROOM)
                await room.expect("event")
                await room.say()
                await answered(room)
                assert [c[0] for c in brain.registry.calls] == ["explain_that"]
        finally:
            await brain.stop()

    run(scenario())


def test_said_on_the_edge_it_is_not_an_answer_either(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path), nlu=NLU,
                            transcriber=FakeTranscriber("a high security story about Microsoft")).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                assert await brain.server.announce_in(ROOM, MSFT)
                await room.expect("event")
                await room.say()
                await room.quiet(0.6)
                assert brain.registry.calls == []
        finally:
            await brain.stop()

    run(scenario())


def test_echo_needs_most_of_the_words():
    from jarvis.remote.server import is_echo

    assert is_echo("Security story about Microsoft Microsoft 365.", MSFT)
    assert not is_echo("explain it", MSFT)
    assert not is_echo("tell me more about that", MSFT)
    assert not is_echo("silence that story", MSFT)
    assert not is_echo("anything", "")


def test_a_room_that_is_not_connected_cannot_be_announced_in(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            assert await brain.server.announce_in(ROOM, "Sir.") is False
            assert await brain.server.listen_in(ROOM) is False
        finally:
            await brain.stop()

    run(scenario())


def test_no_announcement_in_a_room_mid_conversation(tmp_path):
    """The floor is someone's: an announcement there would talk over JARVIS's
    own answer. The announcer then uses the speaker instead."""
    async def scenario():
        brain = await Brain(config(tmp_path, follow_up_s=4.0), nlu=NLU,
                            transcriber=FakeTranscriber("Jarvis, search black holes")).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say()
                await answered(room)                     # its follow-up window is open
                assert await brain.server.announce_in(ROOM, "Sir, an alert.") is False
        finally:
            await brain.stop()

    run(scenario())


# -- the announcer: which speaker -------------------------------------------------


class FakeRooms:
    def __init__(self, room=None, rooms=(), ok=True):
        self.room = room
        self.all = list(rooms) or ([room] if room else [])
        self.ok = ok
        self.calls = []
        #: speaking_in: the room's speaker is about to say this
        self.spoken = []

    def owner_room(self):
        return self.room

    def rooms(self):
        return list(self.all)

    async def announce_in(self, device_id, text):
        self.calls.append(("announce", device_id, text))
        return self.ok

    async def listen_in(self, device_id, seconds=None):
        self.calls.append(("listen", device_id))
        return True

    def speaking_in(self, device_id, text):
        self.spoken.append((device_id, text, len(self.calls)))


def announcer(tmp_path, ha, rooms, **kw):
    async def notify(text):
        kw.setdefault("_notified", []).append(text)
        return "sent"

    return Announcer(ha=ha, voder=FakeVoder(), audio_dir=tmp_path, public_url="http://b:30766",
                     speaker_entity=NEST, volume=60, notify=notify, rooms=rooms,
                     room_speakers=kw.get("room_speakers", {}))


def test_in_the_living_room_it_is_the_nest_and_then_the_laptop_listens(tmp_path):
    ha, rooms = FakeHA(), FakeRooms(ROOM)
    ann = announcer(tmp_path, ha, rooms, room_speakers={ROOM: NEST})
    assert run(ann.say("Sir, an alert.")) == ["nest"]
    assert [c[2]["entity_id"] for c in ha.calls] == [NEST]
    assert rooms.calls == [("listen", ROOM)]


def test_the_room_is_told_before_its_speaker_says_it(tmp_path):
    """Live, 2026-12-14: two announcements back to back; the laptop's window
    from the first heard the Nest say the second and answered it. The room
    is told what is about to be said, before it is played, every time."""
    ha, rooms = FakeHA(), FakeRooms(ROOM)
    ann = announcer(tmp_path, ha, rooms, room_speakers={ROOM: NEST})
    run(ann.say("Welcome back, sir."))
    run(ann.say("Sir, a high security story about Microsoft."))
    assert rooms.spoken == [(ROOM, "Welcome back, sir.", 0),
                            (ROOM, "Sir, a high security story about Microsoft.", 1)]
    assert rooms.calls == [("listen", ROOM), ("listen", ROOM)]


def test_the_bike_on_the_rooms_speaker_tells_the_room_too(tmp_path):
    ha, rooms = FakeHA(), FakeRooms(ROOM, rooms=[ROOM, "office"])
    ann = announcer(tmp_path, ha, rooms, room_speakers={ROOM: NEST})
    run(ann.say("Sir, the motorcycle alarm.", everywhere=True))
    assert [r for r, _, _ in rooms.spoken] == [ROOM]


def test_in_a_room_without_a_speaker_it_is_said_on_the_edge(tmp_path):
    ha, rooms = FakeHA(), FakeRooms("office")
    ann = announcer(tmp_path, ha, rooms, room_speakers={ROOM: NEST})
    assert run(ann.say("Sir, an alert.")) == ["office"]
    assert ha.calls == []
    assert rooms.calls == [("announce", "office", "Sir, an alert.")]


def test_when_the_room_cannot_take_it_the_default_speaker_does(tmp_path):
    ha, rooms = FakeHA(), FakeRooms("office", ok=False)
    ann = announcer(tmp_path, ha, rooms)
    assert run(ann.say("Sir, an alert.")) == ["nest"]
    assert [c[2]["entity_id"] for c in ha.calls] == [NEST]


def test_no_room_known_is_the_default_speaker_and_nobody_listens(tmp_path):
    ha, rooms = FakeHA(), FakeRooms(None, rooms=[ROOM])
    ann = announcer(tmp_path, ha, rooms, room_speakers={ROOM: NEST})
    assert run(ann.say("Sir, an alert.")) == ["nest"]
    assert rooms.calls == []


def test_the_bike_goes_everywhere(tmp_path):
    ha, rooms = FakeHA(), FakeRooms(ROOM, rooms=[ROOM, "office"])
    ann = announcer(tmp_path, ha, rooms, room_speakers={ROOM: NEST})
    where = run(ann.say("Sir, the motorcycle alarm.", watch=True, everywhere=True))
    assert set(where) == {"nest", "office", "watch"}
    assert [c[2]["entity_id"] for c in ha.calls] == [NEST], "the Nest once, not once per room"
    assert ("announce", "office", "Sir, the motorcycle alarm.") in rooms.calls


def test_without_rooms_the_announcer_is_what_m9_built(tmp_path):
    ha = FakeHA()
    ann = Announcer(ha=ha, voder=FakeVoder(), audio_dir=tmp_path, public_url="http://b",
                    speaker_entity=NEST, volume=60)
    assert run(ann.say("Sir.")) == ["nest"]


# -- what was said, explained or silenced --------------------------------------------


def test_explain_it_gives_the_alerts_description(tmp_path):
    att = make(tmp_path)
    a = alert("NodeNotReady", "urgent", summary="worker-2 is not ready")
    a["annotations"]["description"] = "The kubelet on worker-2 has not posted status for 5 minutes."
    att.receive_alerts(webhook(a))
    run(att.tick())
    line = att.explain_last()
    assert "kubelet on worker-2 has not posted status" in line


def test_explain_it_for_a_story_is_its_summary(tmp_path):
    from tests.test_attention import FakeFeed

    s = story(7, "critical", hits={"master": ["k3s"]})
    s["summary"] = "A flaw in k3s lets a pod read the node's secrets."
    s["cves"] = ["CVE-2026-1234"]
    feed = FakeFeed()
    att = make(tmp_path, feed=feed)
    run(att.tick())                       # first start: the cursor
    s["created"] = att.clock() + 100
    feed.stories.append(s)
    att.clock.advance(200)
    run(att.tick())
    line = att.explain_last()
    assert "lets a pod read the node's secrets" in line
    assert "CVE-2026-1234" in line


def test_explain_it_with_nothing_said_lately(tmp_path):
    att = make(tmp_path)
    assert "haven't" in att.explain_last().lower()
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent")))
    run(att.tick())
    att.clock.advance(60 * 60)
    assert "haven't" in att.explain_last().lower()


def test_an_alert_without_a_description_says_so_plainly(tmp_path):
    att = make(tmp_path)
    att.receive_alerts(webhook(alert("ForgejoDown", "urgent", summary="Forgejo is down")))
    run(att.tick())
    line = att.explain_last()
    assert "forgejo is down" in line.lower()


def test_silence_it_keeps_that_alert_to_itself_for_a_day(tmp_path):
    att = make(tmp_path, max_interrupts_per_hour=10)
    att.receive_alerts(webhook(alert("DiskFilling", "urgent", summary="disk filling on worker-1")))
    run(att.tick())
    assert len(att.speaker.said) == 1
    reply = att.silence_last()
    assert "disk filling on worker-1" in reply.lower()
    # it fires again (a new start), and a different alert too
    att.clock.advance(3600)
    att.receive_alerts(webhook(
        alert("DiskFilling", "urgent", starts="2026-12-14T13:00:00Z", fp="fp-2", summary="disk filling"),
        alert("NodeNotReady", "urgent", summary="worker-2 is not ready"),
    ))
    run(att.tick())
    said = [t for t, *_ in att.speaker.said]
    assert len(said) == 2 and "worker-2" in said[1] and "disk" not in said[1].lower()
    assert "DiskFilling" in att.alert_digest() or "disk" in att.alert_digest().lower(), \
        "silenced is not forgotten: it is still in the digest"
    # a day later it speaks again
    att.clock.advance(24 * 3600)
    att.receive_alerts(webhook(alert("DiskFilling", "urgent", starts="2026-12-15T14:00:00Z", fp="fp-3")))
    run(att.tick())
    assert len(att.speaker.said) == 3


def test_the_motorcycle_alarm_cannot_be_silenced(tmp_path):
    att = make(tmp_path)
    att.receive_alerts(webhook(alert("BikeMotion", "critical", source="swetrack")))
    run(att.tick())
    assert "can't" in att.silence_last().lower() or "cannot" in att.silence_last().lower()
    att.clock.advance(600)
    att.receive_alerts(webhook(alert("BikeMotion", "critical", source="swetrack", starts="2026-12-14T12:10:00Z",
                                     fp="fp-bike-2")))
    run(att.tick())
    assert len(att.speaker.said) == 2


def test_the_bike_is_announced_everywhere_and_the_rest_only_in_the_room(tmp_path):
    att = make(tmp_path)
    att.receive_alerts(webhook(alert("BikeMotion", "critical", source="swetrack")))
    run(att.tick())
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent")))
    run(att.tick())
    assert att.speaker.everywhere == [True, False]


# -- the skills --------------------------------------------------------------------------


class Ctx:
    def __init__(self, attention):
        self.attention = attention


def test_the_two_skills_ask_the_attention_loop():
    from jarvis.skills.builtin import explain_that, silence_that

    class Att:
        def explain_last(self):
            return "explained"

        def silence_last(self):
            return "silenced"

    assert explain_that.run(Ctx(Att())) == "explained"
    assert silence_that.run(Ctx(Att())) == "silenced"
    assert "sir" in explain_that.run(Ctx(None)).lower()
    assert "sir" in silence_that.run(Ctx(None)).lower()
    for skill in (explain_that, silence_that):
        assert skill.MANIFEST.voice == "jarvis"
        assert len(skill.MANIFEST.examples) >= 6


def test_room_speakers_are_read_from_config(tmp_path):
    from jarvis.config import load_config

    path = tmp_path / "config.toml"
    path.write_text('[home]\nroom_speakers = { livingroom = "media_player.nest" }\n')
    assert load_config(path).home.room_speakers == {"livingroom": "media_player.nest"}
    path.write_text('[home]\nroom_speakers = "media_player.nest"\n')
    assert load_config(path).home.room_speakers == {}
