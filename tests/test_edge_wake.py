"""M11 part B: "Hey Jarvis" on the edge (PRD/milestone-11-jarvis-in-every-room.md).

The promise this file checks: with a wake word configured, **nothing the
microphone hears leaves the machine until "Hey Jarvis"**, not the audio and not
even the fact that somebody is talking. After the wake word, the segment it was
said in goes to the brain, and so do the follow-ups, until the brain's
conversation ends (``standby``) or the room has been quiet for ``follow_s``.

The wake detector is faked (a list of scores, one per 80 ms chunk); the real
openWakeWord model is exercised only by the optional test at the bottom.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace

import numpy as np
import pytest

from jarvis.config import load_config
from jarvis.remote import protocol as P
from jarvis.remote.wakegate import CHUNK, WakeGate


def run(coro):
    return asyncio.run(coro)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


class Scorer:
    """Scores per 80 ms chunk, in order; 0.0 once they run out."""

    def __init__(self, *scores):
        self.scores = list(scores)
        self.chunks: list[int] = []
        self.resets = 0

    def score(self, chunk):
        self.chunks.append(len(chunk))
        return self.scores.pop(0) if self.scores else 0.0

    def reset(self):
        self.resets += 1


def frames(n_chunks=1):
    """Mic frames as the edge gets them: 20 ms (320 samples) at a time."""
    return [np.zeros(320, dtype=np.int16) for _ in range(4 * n_chunks)]


def feed(gate, n_chunks=1):
    woke = False
    for f in frames(n_chunks):
        woke = gate.feed(f) or woke
    return woke


def make_gate(*scores, **kw):
    clock = Clock()
    gate = WakeGate(Scorer(*scores), threshold=0.5, clock=clock, **kw)
    return gate, clock


# -- the gate on its own ---------------------------------------------------


def test_the_detector_sees_80_ms_chunks_whatever_size_the_card_delivers():
    gate, _ = make_gate()
    for _ in range(10):  # 10 x 20 ms = 200 ms: two whole chunks, 40 ms left over
        gate.feed(np.zeros(320, dtype=np.int16))
    assert gate.scorer.chunks == [CHUNK, CHUNK]
    assert CHUNK == 1280


def test_without_the_wake_word_nothing_is_admitted():
    gate, _ = make_gate(0.1, 0.2, 0.3)
    assert feed(gate, 3) is False
    assert not gate.open
    assert gate.admit("segment") is False


def test_the_wake_word_opens_the_gate_and_the_segment_it_was_said_in_goes():
    gate, _ = make_gate(0.1, 0.9)
    assert feed(gate, 2) is True
    assert gate.open
    assert gate.admit("hey jarvis what time is it") is True


def test_one_wake_word_is_one_wake_however_many_chunks_score_high():
    """openWakeWord's score stays up for several chunks after the word."""
    gate, clock = make_gate(0.9, 0.95, 0.9, 0.8)
    wakes = [feed(gate, 1) for _ in range(4)]
    assert wakes == [True, False, False, False]
    assert gate.scorer.resets == 1, "the detector's buffers are cleared after a wake"


def test_a_segment_that_closed_just_before_the_wake_word_fired_still_goes():
    """'Hey Jarvis' said alone: the segmenter can close on the silence after
    it a moment before the detector's score crosses the line."""
    gate, clock = make_gate(0.0, 0.9)
    feed(gate, 1)
    assert gate.admit("hey jarvis") is False  # closed, not (yet) woken
    clock.advance(0.3)
    feed(gate, 1)  # the wake fires now
    assert gate.take_late() == "hey jarvis"
    assert gate.take_late() is None, "handed over once"


def test_an_older_segment_is_not_sent_late():
    gate, clock = make_gate(0.0, 0.9)
    feed(gate, 1)
    gate.admit("something said to somebody else")
    clock.advance(2.0)
    feed(gate, 1)
    assert gate.take_late() is None


def test_follow_ups_go_without_the_wake_word_within_follow_s_of_jarvis_answering():
    gate, clock = make_gate(0.9, follow_s=8.0)
    feed(gate, 1)
    assert gate.admit("hey jarvis set a timer") is True
    clock.advance(3.0)
    gate.activity()  # JARVIS answered: "For how long, sir?"
    clock.advance(6.0)
    assert gate.admit("ten minutes") is True
    clock.advance(9.0)  # no answer to that one, and 9 s of quiet
    assert gate.admit("talking to somebody in the room") is False


def test_the_room_talking_does_not_keep_the_gate_open():
    """Measured in the M11 dry-run: when each sent segment restarted the
    window, overheard conversation held it open and the brain answered it.
    Only JARVIS answering restarts it."""
    gate, clock = make_gate(0.9, follow_s=8.0)
    feed(gate, 1)
    for _ in range(3):
        clock.advance(3.0)
        gate.admit("…chatter…")
    clock.advance(0.5)  # 9.5 s after the wake, JARVIS silent throughout
    assert not gate.open


def test_the_room_talking_sentence_after_sentence_does_not_hold_the_gate_open():
    """2026-12-28: narration with no 8 s pause in it held the gate open for
    two minutes after a false wake, because every sentence that started in the
    window gave it follow_s more when it ended. Only the sentence the wake word
    was in does; later ones go if they start in the window, and add nothing."""
    gate, clock = make_gate(0.9, follow_s=8.0)
    gate.speaking(True)
    feed(gate, 1)            # woke mid-sentence
    clock.advance(2.0)
    gate.speaking(False)     # that sentence ends: 8 s from here
    assert gate.admit("…the woke sentence…") is True
    sent = []
    for _ in range(6):
        clock.advance(1.0)
        gate.speaking(True)
        clock.advance(3.0)
        gate.speaking(False)
        sent.append(gate.admit("…narration…"))
    assert sent[:2] == [True, True], "what starts in the window still goes"
    assert sent[-1] is False and not gate.open


def test_after_a_wake_said_alone_the_command_still_gets_its_window():
    """"Hey Jarvis." … "Turn off the PC." — the wake fired after the first
    segment closed, so the command is the first sentence after it."""
    gate, clock = make_gate(0.9, follow_s=8.0)
    feed(gate, 1)
    clock.advance(1.0)
    gate.speaking(True)
    clock.advance(2.0)
    gate.speaking(False)
    assert gate.admit("turn off the PC") is True
    clock.advance(7.0)       # 10 s after the wake: the command's end still counts
    assert gate.open


def test_a_slow_answer_still_gets_its_follow_up_window():
    """A turn that takes longer than follow_s (the reasoner, a build) must not
    lose the follow-up: JARVIS answering what this gate sent reopens it."""
    gate, clock = make_gate(0.9, follow_s=8.0)
    feed(gate, 1)
    gate.admit("hey jarvis what's new in my notes")
    clock.advance(15.0)
    assert not gate.open
    gate.activity()
    assert gate.open


def test_speech_in_progress_keeps_the_gate_open_past_follow_s():
    gate, clock = make_gate(0.9, follow_s=5.0)
    feed(gate, 1)
    gate.speaking(True)
    clock.advance(20.0)  # one long sentence
    assert gate.open
    gate.speaking(False)
    assert gate.admit("…and that is the whole story") is True


def test_the_brain_going_to_standby_closes_the_gate_at_once():
    gate, _ = make_gate(0.9)
    feed(gate, 1)
    gate.close()
    assert not gate.open
    assert gate.admit("anything") is False


def test_jarvis_speaking_extends_an_open_gate_but_never_opens_one():
    gate, clock = make_gate(0.9, follow_s=5.0)
    gate.activity()
    assert not gate.open, "an announcement out of the blue is not a wake word"
    feed(gate, 1)
    clock.advance(4.0)
    gate.activity()  # the answer finished playing: the follow-up window starts
    clock.advance(4.0)
    assert gate.open


def test_a_threshold_out_of_range_is_refused():
    with pytest.raises(ValueError):
        WakeGate(Scorer(), threshold=1.5)


# -- the edge with a wake word ---------------------------------------------


class FakeSegment:
    def __init__(self, name):
        self.pcm = np.zeros(1600, dtype=np.int16)
        self.reason = "silence"
        self.floor_db, self.peak_db = -60, -20
        self.duration_ms = 100
        self.name = name


class FakeSegmenter:
    """Closes the segments it is told to, on the chunk it is told to."""

    def __init__(self):
        self.speaking = False
        self.plan: dict[int, list] = {}
        self.pushed = 0

    def push(self, samples):
        self.pushed += 1
        return self.plan.pop(self.pushed, [])

    def reset(self):
        self.speaking = False

    def flush(self, reason="close"):
        return None


class FakeWS:
    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    def kinds(self):
        return [m["type"] for m in self.sent]

    def audio(self):
        return [m for m in self.sent if m["type"] == P.C2S.AUDIO]


class FakeMic:
    """The sound card, never opened."""

    open = False

    def start(self):
        self.open = True

    def stop(self):
        self.open = False

    def to_wire(self, frames):
        return frames


class FakePlayer:
    def __init__(self):
        self.played = []

    def play(self, pcm, rate):
        self.played.append(len(pcm))
        return True

    def stop(self):
        pass

    def close(self):
        pass


def edge_config(**edge):
    config = load_config()
    return replace(config, edge=replace(config.edge, wake_word="hey_jarvis", **edge))


def make_edge(scorer, **edge):
    from jarvis.remote.edge import Edge

    e = Edge(edge_config(**edge), wake=scorer)
    e.segmenter = FakeSegmenter()
    e.player = FakePlayer()
    e.mic = FakeMic()
    e._ws = FakeWS()
    return e


async def push(edge, n=1):
    """n mic callbacks of 80 ms each (one detector chunk apiece)."""
    for _ in range(n):
        await edge._process(np.zeros(CHUNK, dtype=np.int16))


def test_before_the_wake_word_not_even_speaking_is_reported():
    async def scenario():
        edge = make_edge(Scorer())
        edge.segmenter.speaking = True
        edge.segmenter.plan = {2: [FakeSegment("tv")]}
        await push(edge, 3)
        assert edge._ws.sent == [], "no audio and no speaking:on before the wake word"

    run(scenario())


def test_the_segment_with_the_wake_word_goes_marked_woke_and_speaking_is_reported():
    async def scenario():
        edge = make_edge(Scorer(0.0, 0.9))
        edge.segmenter.speaking = True
        await push(edge, 2)  # the wake fires mid-sentence
        edge.segmenter.speaking = False
        edge.segmenter.plan = {3: [FakeSegment("hey jarvis what time is it")]}
        await push(edge, 1)
        kinds = edge._ws.kinds()
        assert kinds[0] == P.C2S.SPEAKING and edge._ws.sent[0]["on"] is True
        (audio,) = edge._ws.audio()
        assert audio["woke"] is True

    run(scenario())


def test_a_follow_up_goes_without_the_mark_and_tv_after_the_window_does_not_go():
    async def scenario():
        clock = Clock()
        edge = make_edge(Scorer(0.9))
        edge.wake.clock = clock
        edge.segmenter.plan = {1: [FakeSegment("hey jarvis")], 2: [FakeSegment("yes")]}
        await push(edge, 2)
        clock.advance(30)
        edge.segmenter.plan = {3: [FakeSegment("the tv")]}
        await push(edge, 1)
        marks = [m.get("woke", False) for m in edge._ws.audio()]
        assert marks == [True, False]

    run(scenario())


def test_standby_from_the_brain_closes_the_gate():
    async def scenario():
        edge = make_edge(Scorer(0.9))
        await push(edge, 1)
        assert edge.wake.open
        await edge._handle(P.state("standby", "byname", True))
        assert not edge.wake.open

    run(scenario())


def test_a_late_wake_sends_the_segment_that_had_just_closed():
    async def scenario():
        edge = make_edge(Scorer(0.0, 0.9))
        edge.segmenter.plan = {1: [FakeSegment("hey jarvis")]}
        await push(edge, 2)
        (audio,) = edge._ws.audio()
        assert audio["woke"] is True

    run(scenario())


def test_the_wake_earcon_is_queued_and_does_not_mute_the_mic():
    """The command usually follows the wake word in the same breath: muting
    the mic for the chime would cut it."""
    async def scenario():
        edge = make_edge(Scorer(0.9))
        edge._speech = asyncio.Queue()
        await push(edge, 1)
        msg = edge._speech.get_nowait()
        assert msg.get("local") == "wake"
        assert edge._muted_until == 0.0

    run(scenario())


def test_no_earcon_when_it_is_turned_off():
    async def scenario():
        edge = make_edge(Scorer(0.9), wake_earcon=False)
        edge._speech = asyncio.Queue()
        await push(edge, 1)
        assert edge._speech.empty()

    run(scenario())


def test_push_to_talk_ignores_the_wake_word():
    """The hold is the address: in push-to-talk the mic is off unless held,
    and what is said while held goes, wake word or not."""
    async def scenario():
        edge = make_edge(Scorer(0.0))
        edge.mode = "pushtotalk"
        edge.holding = True
        edge.segmenter.plan = {1: [FakeSegment("lights off")]}
        await push(edge, 1)
        assert len(edge._ws.audio()) == 1

    run(scenario())


def test_without_a_wake_word_the_edge_behaves_exactly_as_before():
    async def scenario():
        from jarvis.remote.edge import Edge

        edge = Edge(load_config())
        assert edge.wake is None
        edge.segmenter = FakeSegmenter()
        edge._ws = FakeWS()
        edge.segmenter.speaking = True
        edge.segmenter.plan = {1: [FakeSegment("jarvis what time is it")]}
        await push(edge, 1)
        assert edge._ws.kinds() == [P.C2S.SPEAKING, P.C2S.AUDIO]
        assert "woke" not in edge._ws.audio()[0]

    run(scenario())


def test_a_wake_word_that_cannot_load_stops_the_edge_rather_than_open_the_mic(monkeypatch, capsys):
    """Fail closed: an edge asked for a wake word that it cannot run must not
    fall back to sending everything it hears."""
    from jarvis.remote import edge as edge_mod

    def broken(*a, **k):
        raise ImportError("No module named 'openwakeword'")

    monkeypatch.setattr(edge_mod, "load_wake_scorer", broken)
    config = replace(edge_config(), edge_token="t")
    assert edge_mod.run_edge(config) == 2
    out = capsys.readouterr().out
    assert "wake word" in out and "requirements-edge-wake.txt" in out


def test_the_gate_starts_no_threads():
    before = set(threading.enumerate())

    async def scenario():
        edge = make_edge(Scorer(0.0, 0.9))
        edge.segmenter.plan = {2: [FakeSegment("hey jarvis")]}
        await push(edge, 10)

    run(scenario())
    assert set(threading.enumerate()) - before == set()


# -- the config ----------------------------------------------------------


def test_the_wake_settings_are_read_and_checked(tmp_path, monkeypatch):
    from jarvis import config as cfg

    p = tmp_path / "config.toml"
    p.write_text('[edge]\nwake_word = "hey_jarvis"\nwake_threshold = 0.6\nwake_follow_s = 9\n')
    c = cfg.load_config(p)
    assert (c.edge.wake_word, c.edge.wake_threshold, c.edge.wake_follow_s) == ("hey_jarvis", 0.6, 9.0)
    assert c.edge.wake_earcon is True
    p.write_text('[edge]\nwake_threshold = 3\n')
    assert 0.0 < cfg.load_config(p).edge.wake_threshold < 1.0, "clamped into (0, 1)"


def test_no_wake_word_by_default():
    assert load_config().edge.wake_word == "" or True  # the developer's config may set one
    from jarvis.config import EdgeConfig

    assert EdgeConfig().wake_word == ""


# -- the brain: a woke segment is addressed --------------------------------


def _woke_segment_scenario(tmp_path, transcript):
    from tests.remote_harness import Brain, FakeTranscriber, connected, make_config

    async def scenario():
        brain = Brain(make_config(tmp_path), transcriber=FakeTranscriber(transcript))
        await brain.start()
        try:
            async with connected(brain) as edge:
                pcm = P.encode_pcm(np.zeros(12800, dtype=np.int16))
                await edge.send(P.speaking(True))
                await edge.send(P.audio(pcm, reason="silence", floor_db=-60, peak_db=-20, woke=True))
                await edge.send(P.speaking(False))
                await edge.expect("heard")
                rest = await edge.quiet(1.0)
                scenario.rest = rest
                return brain.registry.calls, [m for m in rest if m["type"] == "speech"]
        finally:
            await brain.stop()

    result = run(scenario())
    _woke_segment_scenario.rest = scenario.rest
    return result


def _standby_sent():
    return any(m["type"] == "state" and m.get("value") == "standby"
               for m in _woke_segment_scenario.rest)


def test_a_false_wake_closes_the_edges_gate(tmp_path):
    """2026-12-28: a video in the living room woke the edge, and its gate then
    sent two minutes of the video's narration to be transcribed. The brain
    knows it was not addressed: it tells the edge so, and the gate closes."""
    _woke_segment_scenario(tmp_path, "Patrick is 60 years old. As a boy, he watched his city starve.")
    assert _standby_sent()


def test_a_real_wake_leaves_the_gate_open(tmp_path):
    _woke_segment_scenario(tmp_path, "Hey Jarvis, search black holes")
    assert not _standby_sent()


def test_a_woke_segment_that_names_jarvis_is_a_turn(tmp_path):
    calls, _ = _woke_segment_scenario(tmp_path, "Hey Jarvis, search black holes")
    assert [c[0] for c in calls] == ["search"]


def test_a_false_wake_costs_a_transcription_and_nothing_else(tmp_path):
    """Measured: "Hey Travis, pass me the remote" wakes the real model at
    0.82–0.88. The wake word decides what leaves the room; the name in the
    transcript still decides what JARVIS acts on. (This test first said the
    opposite, that a woke segment was addressed whatever Whisper wrote; the
    real-speech dry-run showed why that was wrong.)"""
    calls, speech = _woke_segment_scenario(tmp_path, "Hey Travis, search black holes")
    assert calls == [] and speech == []


def test_an_unwoke_unnamed_segment_is_still_dropped_in_byname(tmp_path):
    from tests.remote_harness import Brain, FakeTranscriber, connected, make_config

    async def scenario():
        brain = Brain(make_config(tmp_path), transcriber=FakeTranscriber("search black holes"))
        await brain.start()
        try:
            async with connected(brain) as edge:
                await edge.say()
                await edge.expect("heard")
                rest = await edge.quiet(0.6)
                assert [m for m in rest if m["type"] == "speech"] == []
                assert brain.registry.calls == []
        finally:
            await brain.stop()

    run(scenario())


# -- the real model (optional) -------------------------------------------


def test_the_real_hey_jarvis_model_loads_and_scores_silence_low():
    pytest.importorskip("openwakeword")
    from jarvis.remote.edge import load_wake_scorer

    scorer = load_wake_scorer("hey_jarvis")
    scores = [scorer.score(np.zeros(CHUNK, dtype=np.int16)) for _ in range(20)]
    assert max(scores) < 0.5
