"""M10 part D: M9's attention loop learns about the Voice PE
(PRD/milestone-10-hey-jarvis-voice-pe.md § D).

- **Where to speak**: a speaker in ``[home] room_speakers`` (or ``speaker``)
  may be an Assist satellite. The bedroom's is the Voice PE, room
  ``voice-pe``: an announcement there is ``assist_satellite.start_conversation``
  with the same WAV URL the Nest gets, so the Voice PE says it and then
  listens without the wake word ("explain it", "silence it"); the answer comes
  back as an ordinary ``/converse`` turn. The motorcycle alarm is
  ``assist_satellite.announce`` (said, nobody asked to answer), as it is
  everywhere else.
- **In a conversation**: the satellite ``listening`` / ``processing`` /
  ``responding`` counts as busy, so held announcements wait; it going back
  to idle is a break, like the end of a watch session.
- **Late lines** (known issue #24): what JARVIS says in the Voice PE's room
  after its ``/converse`` answer went back (a turn past the time limit, a
  background job's notice, a background question) is said on the Voice PE;
  a question with ``start_conversation``, so it can be answered. The standby
  line is not: nobody needs to hear that JARVIS stopped listening.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace

from jarvis.attention import AttentionSettings
from jarvis.attention.announce import Announcer
from jarvis.remote.server import CONVERSE_DEVICE, HOLDING
from tests.remote_harness import Brain
from tests.test_attention import FakeHA, FakeSpeaker, FakeVoder, alert, make, webhook
from tests.test_converse import SlowRegistry, config
from tests.test_follow_you import NEST, ROOM, FakeRooms

VPE = "assist_satellite.home_assistant_voice_094ce6_assist_satellite"


def run(coro):
    return asyncio.run(coro)


def announcer(tmp_path, ha, rooms=None, *, speaker=NEST, room_speakers=None, notified=None):
    async def notify(text):
        if notified is not None:
            notified.append(text)
        return "sent"

    return Announcer(ha=ha, voder=FakeVoder(), audio_dir=tmp_path, public_url="http://b:30766",
                     speaker_entity=speaker, volume=60, notify=notify, rooms=rooms,
                     room_speakers=room_speakers if room_speakers is not None
                     else {ROOM: NEST, CONVERSE_DEVICE: VPE})


def _wav_url(url):
    return url.startswith("http://b:30766/announce/") and url.endswith(".wav")


# -- where to speak ------------------------------------------------------------


def test_in_the_bedroom_the_voice_pe_says_it_and_then_listens(tmp_path):
    ha, rooms = FakeHA(), FakeRooms(CONVERSE_DEVICE)
    ann = announcer(tmp_path, ha, rooms)
    assert run(ann.say("Sir, worker-2 is not ready.")) == [CONVERSE_DEVICE]
    ((domain, service, data),) = ha.calls
    assert (domain, service) == ("assist_satellite", "start_conversation")
    assert data["entity_id"] == VPE
    assert _wav_url(data["start_media_id"])
    assert data["start_message"] == "Sir, worker-2 is not ready."
    assert "announce_volume" not in data, "a Music Assistant field; the satellite has none"
    # The satellite listens by itself: no edge window to open.
    assert rooms.calls == []


def test_the_voice_pe_call_waits_for_the_line_to_be_said(tmp_path):
    ha = FakeHA()
    ann = announcer(tmp_path, ha, FakeRooms(CONVERSE_DEVICE))
    run(ann.say("Sir, a test."))
    assert ha.timeouts == [Announcer.PLAY_TIMEOUT_S]


def test_in_the_living_room_it_is_still_the_nest(tmp_path):
    ha, rooms = FakeHA(), FakeRooms(ROOM, rooms=[ROOM, CONVERSE_DEVICE])
    ann = announcer(tmp_path, ha, rooms)
    assert run(ann.say("Sir, an alert.")) == ["nest"]
    assert [(d, s, c["entity_id"]) for d, s, c in ha.calls] == \
        [("music_assistant", "play_announcement", NEST)]
    assert rooms.calls == [("listen", ROOM)]


def test_the_voice_pe_failing_falls_back_to_the_watch(tmp_path):
    ha, notified = FakeHA(), []
    ha.fail = True
    ann = announcer(tmp_path, ha, FakeRooms(CONVERSE_DEVICE), notified=notified)
    assert run(ann.say("Sir, Forgejo is down.")) == ["watch"]
    assert notified == ["Sir, Forgejo is down."]


def test_the_bike_is_announced_on_the_voice_pe_without_listening(tmp_path):
    ha = FakeHA()
    rooms = FakeRooms(CONVERSE_DEVICE, rooms=[ROOM, CONVERSE_DEVICE])
    ann = announcer(tmp_path, ha, rooms)
    where = run(ann.say("Sir, the motorcycle alarm.", everywhere=True))
    calls = {(d, s): c for d, s, c in ha.calls}
    assert set(calls) == {("music_assistant", "play_announcement"), ("assist_satellite", "announce")}
    vpe = calls[("assist_satellite", "announce")]
    assert vpe["entity_id"] == VPE and _wav_url(vpe["media_id"])
    assert vpe["message"] == "Sir, the motorcycle alarm."
    assert "nest" in where and CONVERSE_DEVICE in where
    assert not any(c[0] == "announce" for c in rooms.calls), \
        "the Voice PE's room is said on its speaker, not through announce_in"


def test_the_default_speaker_may_be_the_voice_pe(tmp_path):
    """No room known, ``[home] speaker`` naming the satellite: M9's default
    speaker, and it can still be answered."""
    ha = FakeHA()
    ann = announcer(tmp_path, ha, FakeRooms(None), speaker=VPE, room_speakers={})
    assert run(ann.say("Sir, an alert.")) == [VPE]
    ((domain, service, data),) = ha.calls
    assert (domain, service, data["entity_id"]) == ("assist_satellite", "start_conversation", VPE)


# -- late lines (known issue #24) ----------------------------------------------


def test_a_late_line_is_announced_on_the_room_s_voice_pe(tmp_path):
    ha = FakeHA()
    ann = announcer(tmp_path, ha, FakeRooms(ROOM))
    assert run(ann.say_in(CONVERSE_DEVICE, "I've learned to flip a coin, sir.")) == [CONVERSE_DEVICE]
    ((domain, service, data),) = ha.calls
    assert (domain, service, data["entity_id"]) == ("assist_satellite", "announce", VPE)
    assert data["message"] == "I've learned to flip a coin, sir."


def test_a_late_question_on_the_voice_pe_can_be_answered(tmp_path):
    ha = FakeHA()
    ann = announcer(tmp_path, ha, FakeRooms(ROOM))
    run(ann.say_in(CONVERSE_DEVICE, "I can't build that myself, sir. Shall I hand it to Edith?"))
    ((domain, service, data),) = ha.calls
    assert (domain, service) == ("assist_satellite", "start_conversation")


def test_a_late_line_in_a_room_without_a_speaker_is_said_where_you_are(tmp_path):
    ha, rooms = FakeHA(), FakeRooms(ROOM)
    ann = announcer(tmp_path, ha, rooms, room_speakers={ROOM: NEST})
    assert run(ann.say_in("kitchen-pe", "Done, sir.")) == ["nest"]
    assert [c[2]["entity_id"] for c in ha.calls] == [NEST]


# -- in a conversation: the satellite's own state --------------------------------


def _vpe_attention(tmp_path, ha, speaker):
    return make(tmp_path, ha=ha, speaker=speaker, satellites=(VPE,))


def test_an_urgent_alert_waits_while_the_voice_pe_is_in_a_conversation(tmp_path):
    for state in ("listening", "processing", "responding"):
        ha, speaker = FakeHA(**{VPE: state}), FakeSpeaker()
        att = _vpe_attention(tmp_path / state, ha, speaker)
        att.receive_alerts(webhook(alert("NodeDown", "critical")))
        run(att.tick())
        assert speaker.said == [], state


def test_the_voice_pe_going_idle_is_a_break_and_the_held_line_is_said(tmp_path):
    ha, speaker = FakeHA(**{VPE: "responding"}), FakeSpeaker()
    att = _vpe_attention(tmp_path, ha, speaker)
    att.receive_alerts(webhook(alert("DiskFilling", "high")))   # a "break" item
    run(att.tick())
    assert speaker.said == []
    ha.states[VPE] = "idle"
    run(att.tick())
    assert len(speaker.said) == 1 and "disk" in speaker.said[0][0].lower()


def test_an_idle_voice_pe_is_not_a_break_by_itself(tmp_path):
    ha, speaker = FakeHA(**{VPE: "idle"}), FakeSpeaker()
    att = _vpe_attention(tmp_path, ha, speaker)
    att.receive_alerts(webhook(alert("DiskFilling", "high")))
    run(att.tick())
    run(att.tick())
    assert speaker.said == []


def test_an_unreadable_voice_pe_is_not_a_conversation(tmp_path):
    ha, speaker = FakeHA(), FakeSpeaker()        # no state for it at all
    att = _vpe_attention(tmp_path, ha, speaker)
    att.receive_alerts(webhook(alert("NodeDown", "critical")))
    run(att.tick())
    assert len(speaker.said) == 1


def test_the_satellites_are_the_speakers_that_are_satellites(tmp_path):
    from tests.remote_harness import make_config

    cfg = make_config(tmp_path)
    cfg = replace(cfg, home=replace(cfg.home, speaker=NEST,
                                    room_speakers={ROOM: NEST, CONVERSE_DEVICE: VPE}))
    assert AttentionSettings.from_config(cfg).satellites == (VPE,)


# -- the brain: late lines leave through the announcer ----------------------------


def test_a_turn_past_the_time_limit_is_said_on_the_voice_pe_when_it_lands(tmp_path):
    async def scenario():
        b = Brain(config(tmp_path))
        b.orchestrator.registry = b.registry = SlowRegistry(1.0)
        late = []

        async def deliver(device_id, text):
            late.append((device_id, text))

        b.server.late_lines = deliver
        brain = await b.start()
        try:
            out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                              timeout_s=0.3)
            assert out["speech"] == HOLDING
            for _ in range(60):
                if late:
                    break
                await asyncio.sleep(0.05)
            assert late == [(CONVERSE_DEVICE, "done:search")]
        finally:
            await brain.stop()

    run(scenario())


def test_the_standby_line_is_not_announced(tmp_path):
    async def scenario():
        b = Brain(config(tmp_path))
        late = []

        async def deliver(device_id, text):
            late.append((device_id, text))

        b.server.late_lines = deliver
        brain = await b.start()
        try:
            out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE)
            assert out["speech"] == "done:search"
            from tests.test_rooms import until_standby

            await until_standby(brain)
            await asyncio.sleep(0.8)
            assert late == []
        finally:
            await brain.stop()

    run(scenario())


def test_without_an_announcer_late_lines_are_logged_as_before(tmp_path, caplog):
    async def scenario():
        b = Brain(config(tmp_path))
        b.orchestrator.registry = b.registry = SlowRegistry(0.6)
        brain = await b.start()
        try:
            await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE, timeout_s=0.2)
            await asyncio.sleep(1.2)
        finally:
            await brain.stop()

    with caplog.at_level("INFO"):
        run(scenario())
    assert "not delivered" in caplog.text


def test_late_lines_add_no_threads(tmp_path):
    before = {t.ident for t in threading.enumerate()}

    async def scenario():
        b = Brain(config(tmp_path))
        b.orchestrator.registry = b.registry = SlowRegistry(0.4)

        async def deliver(device_id, text):
            pass

        b.server.late_lines = deliver
        brain = await b.start()
        try:
            for _ in range(3):
                await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                            timeout_s=0.1)
                await asyncio.sleep(0.8)
        finally:
            await brain.stop()

    run(scenario())
    import time

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        extra = [t for t in threading.enumerate() if t.ident not in before and t.is_alive()]
        if not extra:
            break
        time.sleep(0.05)
    assert extra == [], [t.name for t in extra]
