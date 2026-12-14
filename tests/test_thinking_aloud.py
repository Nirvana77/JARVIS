"""Thinking aloud: an instant response, the real answer when it is ready.

The owner, 2026-12-14: "make Jarvis speak a middle message in between
thoughts, like how people speak while thinking", so that the response is
instant while the meaning takes the time it takes.

- Nothing said ``[persona] filler_after_s`` into a turn: a short line in the
  persona's voice ("One moment, sir."), and the work carries on.
- Still nothing at ``still_after_s``: one more ("Still working on it, sir.").
- The answer never talks over a filler: it waits for it to finish.
- A quick turn gets no filler, and a filler is not part of what the turn
  said (memory, the interaction log): it is not an answer.
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading
import time

from jarvis.config import load_config
from tests.test_reasoning import make_orch


def config_with(**persona):
    config = load_config()
    return dataclasses.replace(config, persona=dataclasses.replace(config.persona, **persona))


class TimedTTS:
    """Speaking takes ``speak_s``; records when each line started and ended,
    and whether two ever overlapped."""

    def __init__(self, persona, speak_s=0.05):
        self.persona = persona
        self.speak_s = speak_s
        self.spans = []
        self._busy = threading.Lock()
        self.overlapped = False

    def say(self, text):
        if not self._busy.acquire(blocking=False):
            self.overlapped = True
            self._busy.acquire()
        try:
            start = time.monotonic()
            self.persona.spoken.append(text)
            time.sleep(self.speak_s)
            self.spans.append((text, start, time.monotonic()))
        finally:
            self._busy.release()


def slow_orch(work_s, speak_s=0.05, **persona):
    orch = make_orch(config=config_with(**persona))
    orch.tts = TimedTTS(orch._persona, speak_s=speak_s)
    orch.registry.on_dispatch = lambda: time.sleep(work_s)
    return orch


def turn(orch, text="search black holes", label="search"):
    asyncio.run(orch._turn(label, text, 0.95))


def test_a_slow_turn_says_something_at_once_and_answers_after():
    orch = slow_orch(0.5, filler_after_s=0.1, still_after_s=0.0)
    turn(orch)
    spoken = orch._persona.spoken
    assert spoken[0] == "<thinking>"
    assert spoken[-1].startswith("done:search")
    assert len(spoken) == 2


def test_a_quick_turn_gets_no_filler():
    orch = slow_orch(0.0, filler_after_s=0.5, still_after_s=0.0)
    turn(orch)
    assert "<thinking>" not in orch._persona.spoken


def test_a_long_turn_gets_one_more_and_no_more():
    orch = slow_orch(0.7, filler_after_s=0.1, still_after_s=0.3)
    turn(orch)
    spoken = orch._persona.spoken
    assert spoken[:2] == ["<thinking>", "<still_thinking>"]
    assert spoken[2].startswith("done:search")
    assert len(spoken) == 3


def test_the_answer_waits_for_the_filler_to_finish():
    # the work ends while the filler is still being said
    orch = slow_orch(0.15, speak_s=0.3, filler_after_s=0.1, still_after_s=0.0)
    turn(orch)
    assert not orch.tts.overlapped
    (first, _s1, end1), (second, start2, _e2) = orch.tts.spans
    assert first == "<thinking>" and second.startswith("done:search")
    assert start2 >= end1


def test_a_filler_is_not_what_the_turn_said():
    orch = slow_orch(0.4, filler_after_s=0.1, still_after_s=0.0)
    turn(orch)
    _heard, said = orch.memory.device().turns()[-1]
    assert "<thinking>" not in said
    assert said.startswith("done:search")


def test_zero_turns_it_off():
    orch = slow_orch(0.4, filler_after_s=0.0, still_after_s=0.0)
    turn(orch)
    assert "<thinking>" not in orch._persona.spoken


def test_no_filler_is_left_running_after_the_turn():
    orch = slow_orch(0.0, filler_after_s=0.2, still_after_s=0.4)
    before = threading.active_count()

    async def two_turns():
        await orch._turn("search", "search black holes", 0.95)
        await asyncio.sleep(0.6)          # past both delays: nothing may speak now
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    left = asyncio.run(two_turns())
    assert left == []
    assert "<thinking>" not in orch._persona.spoken
    assert threading.active_count() <= before + 1   # the loop's own executor at most


def test_the_jarvis_persona_has_the_lines():
    from jarvis.core.persona import Persona

    config = load_config()
    persona = Persona.load("jarvis", config, None)
    assert persona.line("thinking").endswith("sir.")
    assert persona.line("still_thinking").endswith("sir.")


def test_the_config_defaults():
    config = load_config()
    assert 0 < config.persona.filler_after_s <= 2.0
    assert config.persona.still_after_s > config.persona.filler_after_s
