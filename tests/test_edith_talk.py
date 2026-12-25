"""Talking with Edith (2026-12-25), JARVIS's side: while she works, what the
owner tells her is passed on, what they ask her is asked and her answer said;
a message while she waits for an answer is that answer; asked for a task when
she has none, she starts one that knows what she did last today.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.core.orchestrator import _helper_asked
from jarvis.factory.handover import HandoverState, HandoverUnavailable
from tests.test_autonomous_learning import setup
from tests.test_background_learning import rig, until  # noqa: F401 — `rig` is a fixture
from tests.test_claude_handover import FakeBridge, notices


@pytest.mark.parametrize("text,want", [
    ("Tell Edith to use the Wake-on-LAN button too.", ("task", "use the Wake-on-LAN button too")),
    ("tell Edith that the PC is called Desktop", ("message", "the PC is called Desktop")),
    ("Let Edith know the switch is in the office.", ("message", "the switch is in the office")),
    ("Edith, don't touch the lights.", ("message", "don't touch the lights")),
    ("Hey Edith, also make it say when the PC is on", ("message", "also make it say when the PC is on")),
    ("Send Edith a message saying the token is in the vault", ("message", "the token is in the vault")),
    ("Ask Edith what she is stuck on.", ("question", "what she is stuck on")),
    ("ask Edith why the tests fail", ("question", "why the tests fail")),
    ("Edith, how are you doing it?", ("question", "how are you doing it")),
    ("Ask Edith about the restart button", ("question", "about the restart button")),
    ("Send Edith a task to learn how to turn off my PC", ("task", "turn off my PC")),
    ("Edith, learn how to turn off my PC.", ("task", "turn off my PC")),
])
def test_what_is_said_to_edith(text, want):
    assert _helper_asked(text, "Edith") == want


@pytest.mark.parametrize("text", [
    "how is Edith getting on", "what is Edith doing", "cancel Edith", "tell Edith to stop",
    "turn off my PC", "what did you say", "Edith", "tell my wife I'm late",
])
def test_what_is_not(text):
    assert _helper_asked(text, "Edith") is None


class TalkBridge(FakeBridge):
    """A bridge with a job running, which takes messages."""

    def __init__(self, *, running=True, answers=False, **kw):
        super().__init__(open_jobs=[{"id": "j1", "what": "turn off my PC"}] if running else (), **kw)
        self.name = "Edith"
        self.messages = []
        self._answers = answers

    def message(self, job_id, text, question=False):
        if self.down:
            raise HandoverUnavailable("connection refused")
        self.messages.append((job_id, text, question))
        return {"answered": self._answers and not question}

    def progress(self):
        return None


def _rig(rig, bridge):
    o = setup(rig, None)
    o.handover = bridge
    o.handover_state = HandoverState(rig.tmp / "handover.json")
    return o


def _say(o, text):
    asyncio.run(o.handle("unknown", text, 0.1))


def test_told_while_she_works_is_passed_on(rig):
    bridge = TalkBridge()
    o = _rig(rig, bridge)
    _say(o, "Tell Edith to use the Wake-on-LAN button too.")
    assert bridge.messages == [("j1", "use the Wake-on-LAN button too", False)]
    assert bridge.started == []
    assert rig.voice.spoken[-1] == "<claude_told>"


def test_asked_while_she_works_is_asked(rig):
    bridge = TalkBridge()
    o = _rig(rig, bridge)
    _say(o, "Ask Edith what she is stuck on.")
    assert bridge.messages == [("j1", "what she is stuck on", True)]
    assert rig.voice.spoken[-1] == "<claude_asked>"


def test_her_reply_is_said(rig):
    bridge = TalkBridge()
    o = _rig(rig, bridge)

    async def go():
        o.handover_state.set("j1", after=0, device=None)
        o._follow_handover("j1", 0, None)
        bridge.push("j1", "reply", "Nothing, sir. The tests are running.")
        await until(lambda: notices(o))
        await o.stop_handovers()
    asyncio.run(go())
    assert notices(o)[-1].startswith("<claude_replies>")
    assert "The tests are running." in notices(o)[-1]


def test_a_message_while_she_waits_answers_her(rig):
    bridge = TalkBridge(answers=True)
    o = _rig(rig, bridge)

    async def go():
        waiting = asyncio.ensure_future(o._ask_free("<claude_asks> Which switch?"))
        await asyncio.sleep(0)
        await o.handle("unknown", "tell Edith that the switch is called Desktop PC", 0.1)
        return await asyncio.wait_for(waiting, 2)
    assert asyncio.run(go()) == "the switch is called Desktop PC"
    assert rig.voice.spoken[-1] == "<claude_answered>"
    assert o.pending_questions() == []


def test_a_task_when_she_has_none_starts_one_that_follows_the_last(rig):
    bridge = TalkBridge(running=False)
    o = _rig(rig, bridge)

    async def go():
        await o.handle("unknown", "Tell Edith to also make it say when the PC is on", 0.1)
        await until(lambda: bridge.started)
        await o.stop_handovers()
    asyncio.run(go())
    req, = bridge.started
    assert req["what"] == "also make it say when the PC is on"
    assert req["follows"] is True
    assert bridge.messages == []


def test_a_message_when_she_has_none_is_a_task(rig):
    bridge = TalkBridge(running=False)
    o = _rig(rig, bridge)

    async def go():
        await o.handle("unknown", "Edith, also make it say when the PC is on", 0.1)
        await until(lambda: bridge.started)
        await o.stop_handovers()
    asyncio.run(go())
    assert bridge.started[0]["what"] == "also make it say when the PC is on"


def test_a_question_when_she_has_none_says_how_it_went(rig):
    bridge = TalkBridge(running=False)
    o = _rig(rig, bridge)
    _say(o, "Ask Edith why the tests fail")
    assert bridge.started == [] and bridge.messages == []
    assert rig.voice.spoken[-1] == "<claude_idle>"


def test_the_bridge_down(rig):
    bridge = TalkBridge(down=True)
    o = _rig(rig, bridge)
    _say(o, "Edith, don't touch the lights.")
    assert rig.voice.spoken[-1] == "<claude_unreachable>"


def test_no_bridge(rig):
    o = _rig(rig, None)
    o.handover = None
    _say(o, "ask Claude Code what it is doing now")
    assert rig.voice.spoken[-1] == "<claude_unplugged>"
