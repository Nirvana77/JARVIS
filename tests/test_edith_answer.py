"""2026-12-22, the Voice PE: "Shall I hand it to Edith?" was answered "Yes,
hand it to Edith and tell her to do it through Home Assistant" (Whisper:
"Yes, how did Edith and …"). The answer came back after the 10 s window had
closed, so it was a new request, and the "No." after it went to `correction`.

- a text room (Home Assistant) that was asked a question gets long enough to
  answer it: the question is spoken by the Voice PE first, and the answer
  goes through Home Assistant's own speech-to-text;
- "hand it to her" answers "Shall I hand it to …?" in its own words;
- what the owner said along with the yes goes to Edith with the job.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from jarvis.factory.flows import parse_yes_no
from jarvis.remote import protocol as P
from jarvis.remote.server import TEXT_ANSWER_S, RemoteLink, TextConnection
from tests.test_background_learning import rig, until  # noqa: F401 — `rig` is a fixture
from tests.test_claude_handover import FakeBridge, ask_for_calendar, declining

OFFER = "I can't build 'turn off the PC' myself, sir. Shall I hand it to Edith?"


@pytest.mark.parametrize("answer,want", [
    ("Yes, how did Edith and tell her to do it through home assistant?", True),
    ("Yes, hand it to Edith and tell her to do it through Home Assistant.", True),
    ("Hand it to her.", True),
    ("hand it over", True),
    ("Give it to Edith, she can use Home Assistant.", True),
    ("No.", False),
    ("Don't hand it over.", False),
    ("Turn off my PC.", None),
])
def test_the_offer_is_answered_in_its_own_words(answer, want):
    assert parse_yes_no(answer, OFFER) is want


def test_hand_it_is_no_answer_to_another_question():
    assert parse_yes_no("hand it to her", "Shall I keep it?") is None


def test_what_was_said_with_the_yes_goes_to_edith(rig):
    bridge = FakeBridge()
    o = declining(rig, bridge)
    said = "Yes, hand it to Edith and tell her to do it through home assistant"

    async def go():
        await ask_for_calendar(o, consent=said)
        await until(lambda: bridge.started)
        await o.stop_handovers()
    asyncio.run(go())
    req, = bridge.started
    assert req["said"] == said


@pytest.mark.parametrize("consent", ["Yes please.", "yes, hand it to Claude Code", "Go ahead, sir."])
def test_a_bare_yes_adds_nothing(rig, consent):
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o, consent=consent)
        await until(lambda: bridge.started)
        await o.stop_handovers()
    asyncio.run(go())
    req, = bridge.started
    assert not req.get("said")


def test_the_brief_carries_what_was_said(rig):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("bridge_serve", "services/claude-bridge/serve.py")
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    job = {"what": "turn off the PC", "heard": "Turn off my PC.", "examples": [], "reason": "r",
           "worktree": "/w", "branch": "learn-x",
           "said": "Yes, how did Edith and tell her to do it through home assistant?"}
    brief = serve.brief(job, Path("/repo"))
    assert "tell her to do it through home assistant" in brief
    del job["said"]
    assert "agreed" not in serve.brief(job, Path("/repo"))


# -- the window ---------------------------------------------------------------

def _text_link(config):
    link = RemoteLink(config, voder=object())
    conn = TextConnection("voice-pe")
    link.connect(conn)
    return link, conn


def _answer_after(link, seconds, text):
    t = threading.Timer(seconds, link.submit, args=(text,))
    t.start()
    return t


def test_a_text_room_asked_a_question_gets_time_to_answer(config):
    link, conn = _text_link(config)
    conn.lines = []
    asyncio.run(conn.send(P.text("Shall I hand it to Edith?")))
    t = _answer_after(link, 0.6, "yes")
    started = time.monotonic()
    audio = link.record_utterance(8.0, 1.0, 0.2)
    t.join()
    assert len(audio) and link.transcribe(audio) == "yes"
    assert time.monotonic() - started < 2


def test_a_text_room_told_something_does_not_wait_longer(config):
    link, conn = _text_link(config)
    conn.lines = []
    asyncio.run(conn.send(P.text("I've turned off 3 lights, sir.")))
    t = _answer_after(link, 0.6, "too late")
    audio = link.record_utterance(8.0, 1.0, 0.2)
    t.join()
    assert len(audio) == 0


def test_a_question_said_late_counts_too(config):
    """The offer came after the /converse answer had gone back, as an
    announcement on the Voice PE: the room was still asked."""
    link, conn = _text_link(config)
    conn.late = lambda _line: None
    asyncio.run(conn.send(P.text(OFFER)))
    assert conn.asked_at is not None


def test_the_wait_is_bounded(config):
    assert 20 <= TEXT_ANSWER_S <= 60
    link, conn = _text_link(config)
    conn.lines = []
    asyncio.run(conn.send(P.text("Which one, sir?")))
    conn.asked_at -= TEXT_ANSWER_S + 1     # asked long ago
    audio = link.record_utterance(8.0, 1.0, 0.2)
    assert len(audio) == 0
