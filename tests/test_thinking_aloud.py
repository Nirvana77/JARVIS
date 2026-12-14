"""Thinking aloud: JARVIS talks while it works, until the answer is ready.

The owner, 2026-12-14: "say for example you're asking what is my next
calendar. He will start by saying [something]. And while he does that, in
the background he's still processing ... And if it takes too long ... he
will say something in between, so that the user doesn't think he didn't
answer because he didn't know. So he's always talking until his meaning is
done." And then: the opening is a funny remark on the request, "like I'm
speaking to the personality it is based on". No limit on its words or on
how long it takes to say; only on how long it takes to *write*: 1.5 s at
most. An essay is cut to 5 sentences.

- The work starts at once. If no answer is out ``[persona] ack_after_s``
  into the turn, JARVIS says the **remark**: written by the local reasoner
  from the persona's character and its own lines, in parallel with the
  work, if it is ready ``ack_timeout_s`` into the turn; otherwise the
  persona's plain ``thinking`` line.
- Then, while the work goes on, a short line after every ``still_every_s``
  of silence (``still_thinking``), up to ``MAX_STILL``.
- The answer follows as soon as it is ready, never over a line being said.
- A quick turn says only its answer. None of this is part of what the turn
  said (memory, the interaction log).
- The remark must not answer: one with a number the user did not say, that
  says it is done, or that trails off, is thrown away.
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading
import time

import pytest

from jarvis.config import load_config
from jarvis.core import aloud
from jarvis.core.orchestrator import MAX_STILL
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
        self.t0 = time.monotonic()

    def say(self, text):
        if not self._busy.acquire(blocking=False):
            self.overlapped = True
            self._busy.acquire()
        try:
            start = time.monotonic()
            self.persona.spoken.append(text)
            time.sleep(self.speak_s)
            self.spans.append((text, start - self.t0, time.monotonic() - self.t0))
        finally:
            self._busy.release()


class AckReasoner:
    """Answers the opening-line prompt after ``takes_s`` with ``line``."""

    def __init__(self, line="Black holes again, sir. I'll fetch a torch.", takes_s=0.05):
        self.line = line
        self.takes_s = takes_s
        self.available = True
        self.deadline = None
        self.prompts = []

    def generate(self, system, prompt, **options):
        self.prompts.append((system, prompt, options))
        time.sleep(self.takes_s)
        return self.line


FAST = dict(ack_after_s=0.1, ack_timeout_s=0.3, still_every_s=0.0)


def slow_orch(work_s, speak_s=0.05, reasoner=None, **persona):
    settings = {**FAST, **persona}
    orch = make_orch(reasoner=reasoner, config=config_with(**settings))
    orch.tts = TimedTTS(orch._persona, speak_s=speak_s)
    orch.registry.on_dispatch = lambda: time.sleep(work_s)
    return orch


def turn(orch, text="search black holes", label="search"):
    asyncio.run(orch._turn(label, text, 0.95))


# -- the opening line -------------------------------------------------------------


def test_a_slow_turn_opens_with_a_remark_then_answers():
    reasoner = AckReasoner()
    orch = slow_orch(0.6, reasoner=reasoner)
    turn(orch)
    spoken = orch._persona.spoken
    assert spoken[0] == "Black holes again, sir. I'll fetch a torch.", "the whole remark"
    assert spoken[-1].startswith("done:search")
    assert len(spoken) == 2
    # it was asked about this request, and told what the skill does
    _system, prompt, options = reasoner.prompts[0]
    assert "search black holes" in prompt and "Search." in prompt
    assert options["timeout"] == 0.3, "it may take only ack_timeout_s to write"


def test_the_remark_is_written_in_the_personas_own_voice():
    """The persona's character and its own lines (from the films), not a
    description of a butler."""
    reasoner = AckReasoner()
    orch = slow_orch(0.6, reasoner=reasoner)
    orch._persona.voice_prompt = lambda text: f"You are JARVIS.\nLines: <film lines near {text}>"
    turn(orch)
    system, _prompt, _options = reasoner.prompts[0]
    assert system.startswith("You are JARVIS.")
    assert "<film lines near search black holes>" in system
    assert "funny" in system


def test_the_opening_line_starts_while_the_work_is_running():
    orch = slow_orch(0.6, reasoner=AckReasoner())
    turn(orch)
    (_first, start, _end) = orch.tts.spans[0]
    assert start < 0.35, "said at once, not after the work"


def test_a_remark_not_written_in_time_gives_the_plain_line():
    orch = slow_orch(0.8, reasoner=AckReasoner(takes_s=1.0))     # ack_timeout_s 0.3
    turn(orch)
    assert orch._persona.spoken[0] == "<thinking>"


def test_an_answer_ready_before_the_remark_is_not_held_back():
    orch = slow_orch(0.15, reasoner=AckReasoner(takes_s=0.25), ack_timeout_s=1.0)
    turn(orch)
    assert len(orch._persona.spoken) == 1
    assert orch._persona.spoken[0].startswith("done:search")


def test_without_a_reasoner_it_is_the_plain_line():
    orch = slow_orch(0.5)
    turn(orch)
    assert orch._persona.spoken[0] == "<thinking>"


def test_an_unclear_turn_is_not_paraphrased():
    """What the NLU could not place, the reasoner must not pretend to have
    understood in the opening line."""
    assert aloud.paraphrasable("unknown") is False
    assert aloud.paraphrasable("teach") is False          # a dialog, not a skill
    assert aloud.paraphrasable("search") is True


@pytest.mark.parametrize("line", [
    "Your next meeting is at 3 pm, sir.",         # a number nobody said: an answer
    "",                                            # nothing
    # live, 2026-12-14, before the note was written: it claims the result
    "I have noted the dentist appointment for Friday.",
    "Done, sir. Your calendar is open.",
    # live, 2026-12-14: unfinished, and an example said back
    "A dental appointment on a Friday, sir—how very...",
    "A coffee note, sir, how very",
])
def test_an_opening_line_that_answers_or_rambles_is_thrown_away(line):
    assert aloud.acceptable(line, "what is next in my calendar") is None


def test_an_opening_line_keeps_the_numbers_the_user_said():
    line = aloud.acceptable('"A timer for 5 minutes, sir."', "set a timer for 5 minutes")
    assert line == "A timer for 5 minutes, sir."


def test_a_long_remark_is_said_whole():
    """No word limit: the owner."""
    line = ("Another inquiry into the cosmos, sir, though I suspect your curiosity is "
            "more about the metaphor than the physics, as ever.")
    assert aloud.acceptable(line, "search black holes") == line


def test_markdown_is_not_read_out():
    line = aloud.acceptable("Sir, the Eiffel Tower is rather *dramatic* for a **search**.",
                            "search the eiffel tower")
    assert line == "Sir, the Eiffel Tower is rather dramatic for a search."


def test_an_essay_is_cut_to_five_sentences():
    essay = " ".join(f"Point number {w}, sir." for w in
                     ["one", "two", "three", "four", "five", "six", "seven"])
    line = aloud.acceptable(essay, "search black holes")
    assert aloud.sentences(line) == aloud.sentences(essay)[:aloud.MAX_SENTENCES]
    assert aloud.MAX_SENTENCES == 5


# -- always talking until the answer -----------------------------------------------


def test_it_keeps_talking_until_the_answer_is_ready():
    orch = slow_orch(1.6, still_every_s=0.2)   # each line: speech, then the 0.2 s settle
    turn(orch)
    spoken = orch._persona.spoken
    assert spoken[0] == "<thinking>"
    assert spoken[-1].startswith("done:search")
    middle = spoken[1:-1]
    assert len(middle) >= 2 and set(middle) == {"<still_thinking>"}
    assert not orch.tts.overlapped


def test_the_same_still_line_is_not_said_twice_running():
    orch = slow_orch(2.0, speak_s=0.01, still_every_s=0.02)
    lines = iter(["<a>", "<a>", "<b>", "<b>", "<a>", "<b>"] * 10)
    orch._persona.line = lambda event, default="": "<thinking>" if event == "thinking" else next(lines)
    turn(orch)
    stills = [s for s in orch._persona.spoken[1:-1]]
    assert all(a != b for a, b in zip(stills, stills[1:]))


def test_the_gaps_are_silence_after_a_line_not_a_clock():
    orch = slow_orch(1.2, speak_s=0.2, still_every_s=0.25)
    turn(orch)
    spans = orch.tts.spans
    for (_a, _s, end), (_b, start, _e) in zip(spans, spans[1:-1]):
        assert start - end >= 0.2


def test_it_does_not_talk_for_ever():
    orch = slow_orch(3.0, speak_s=0.01, still_every_s=0.02)  # 8 x (0.01 + 0.2 settle + 0.02) < 3
    turn(orch)
    stills = [s for s in orch._persona.spoken if s == "<still_thinking>"]
    assert len(stills) == MAX_STILL


def test_the_answer_waits_for_the_line_being_said():
    orch = slow_orch(0.15, speak_s=0.3)
    turn(orch)
    assert not orch.tts.overlapped
    (first, _s1, end1), (second, start2, _e2) = orch.tts.spans
    assert first == "<thinking>" and second.startswith("done:search")
    assert start2 >= end1


def test_none_of_it_is_what_the_turn_said():
    orch = slow_orch(0.6, reasoner=AckReasoner(), still_every_s=0.2)
    turn(orch)
    _heard, said = orch.memory.device().turns()[-1]
    assert said.startswith("done:search") and "sir" not in said and "<" not in said


def test_zero_turns_it_off():
    orch = slow_orch(0.4, reasoner=AckReasoner(), ack_after_s=0.0, still_every_s=0.1)
    turn(orch)
    assert len(orch._persona.spoken) == 1


def test_nothing_is_left_running_after_the_turn():
    orch = slow_orch(0.0, reasoner=AckReasoner(takes_s=0.5), ack_after_s=0.2, still_every_s=0.2)

    async def a_turn_then_wait():
        await orch._turn("search", "search black holes", 0.95)
        await asyncio.sleep(0.7)          # past every delay: nothing may speak now
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    assert asyncio.run(a_turn_then_wait()) == []
    assert len(orch._persona.spoken) == 1


# -- the persona and the settings -----------------------------------------------------


def test_the_jarvis_persona_has_the_lines():
    from jarvis.core.persona import Persona

    persona = Persona.load("jarvis", load_config(), None)
    assert persona.line("thinking").endswith("sir.")
    assert persona.line("still_thinking").endswith("sir.")


def test_the_config_defaults():
    persona = load_config().persona
    assert 0 < persona.ack_after_s <= 0.6
    assert persona.ack_timeout_s == 1.5           # the owner: written in 1.5 s at most
    assert 2.0 <= persona.still_every_s <= 4.0
