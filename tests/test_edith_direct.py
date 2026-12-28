"""2026-12-24, the Voice PE: "Send Edith a task to learn how to restart or
shut down or wake up my PC using the Home Assistant." went to the reasoner,
which offered "learn how to check the cluster status"; and "Turn off my PC.",
which the factory had declined that morning, got "I could not learn that
earlier today" with no offer of Edith.

- asked for Edith by name, the task goes straight to her: no "Shall I?";
- a request the factory said CANNOT to earlier today is offered to her again.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.core.orchestrator import _task_asked
from tests.test_background_learning import rig, until  # noqa: F401 — `rig` is a fixture
from tests.test_claude_handover import FakeBridge, ask_for_calendar, declining, notices

PC = "restart or shut down or wake up my PC using the Home Assistant"


@pytest.mark.parametrize("text,task", [
    ("Send Edith a task to learn how to restart or shut down or wake up my PC using the Home Assistant.", PC),
    ("Jarvis, send Edith a task to restart or shut down or wake up my PC using the Home Assistant", PC),
    ("Ask Edith to learn how to turn off my PC.", "turn off my PC"),
    ("tell Edith to learn to turn off my PC please", "turn off my PC"),
    ("Edith, learn how to turn off my PC.", "turn off my PC"),
    ("Have Edith learn how to turn off my PC", "turn off my PC"),
    ("Give Edith the job of turning off my PC", "turning off my PC"),
    ("Hand it to Edith: turn off my PC", "turn off my PC"),
    ("Let Edith figure out how to turn off my PC", "turn off my PC"),
    # 2026-12-28, the Voice PE: went to the pc skill, which shut the PC down
    ("Learn with Edith how to fix the PC and turn it back on and off again.",
     "fix the PC and turn it back on and off again"),
    ("Learn together with Edith how to restart my PC", "restart my PC"),
    ("With Edith, learn how to restart my PC", "restart my PC"),
    ("Work out with Edith how to restart my PC", "restart my PC"),
])
def test_a_task_for_edith_is_understood(text, task):
    assert _task_asked(text, "Edith") == task


@pytest.mark.parametrize("text", [
    "tell Edith to stop", "cancel Edith", "how is Edith getting on", "what is Edith doing",
    "send Edith", "ask Edith", "Edith", "turn off my PC", "learn how to turn off my PC",
    "send a message to my wife", "hand it to Edith",
])
def test_other_sentences_are_no_task(text):
    assert _task_asked(text, "Edith") is None


def test_the_name_is_the_setting():
    assert _task_asked("ask Friday to learn how to turn off my PC", "Friday") == "turn off my PC"
    assert _task_asked("ask Claude Code to learn how to turn off my PC", "Edith") == "turn off my PC"


def test_asked_by_name_it_goes_to_her_without_asking(rig):
    bridge = FakeBridge()
    bridge.name = "Edith"
    o = declining(rig, bridge)
    text = "Send Edith a task to learn how to restart or shut down or wake up my PC using the Home Assistant."

    async def go():
        await o.handle("unknown", text, 0.1)
        await until(lambda: bridge.started)
        await until(lambda: notices(o) or "<handed_over_asked>" in rig.voice.spoken)
        await o.stop_handovers()
    asyncio.run(go())
    req, = bridge.started
    assert req["what"] == PC
    assert req["heard"] == text
    assert "<handover_offer>" not in rig.voice.spoken
    assert "<handed_over_asked>" in rig.voice.spoken + notices(o)


def test_asked_by_name_without_a_bridge(rig):
    o = declining(rig, None)
    o.handover = None

    async def go():
        await o.handle("unknown", "ask Claude Code to learn how to turn off my PC", 0.1)
    asyncio.run(go())
    assert "<claude_unplugged>" in rig.voice.spoken


def test_asked_by_name_with_the_bridge_down(rig):
    bridge = FakeBridge(down=True)
    bridge.name = "Edith"
    o = declining(rig, bridge)

    async def go():
        await o.handle("unknown", "ask Edith to learn how to turn off my PC", 0.1)
        await until(lambda: notices(o) or any("can't" in s.lower() for s in rig.voice.spoken))
        await o.stop_handovers()
    asyncio.run(go())
    assert bridge.started == []
    assert any("can't" in s.lower() for s in rig.voice.spoken + notices(o))


def test_a_cannot_earlier_today_is_offered_again(rig):
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o, consent="no")
        await until(lambda: not o._handovers)
        rig.voice.spoken.clear()
        o._notices.clear()
        await o.handle("unknown", "learn how to check my calendar", 0.1)
        await until(lambda: o.pending_questions())
        assert "<learn_failed_today>" not in rig.voice.spoken
        o.stt.feed("yes")
        await o._safe_point()
        await until(lambda: bridge.started)
        await o.stop_handovers()
    asyncio.run(go())
    assert bridge.started[0]["what"] == "check my calendar"


def test_the_brief_of_a_direct_job_says_the_factory_did_not_try():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("bridge_serve2", "services/claude-bridge/serve.py")
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    job = {"what": PC, "heard": "x", "examples": [], "reason": "whatever", "worktree": "/w",
           "branch": "learn-x", "direct": True}
    brief = serve.brief(job, Path("/repo"))
    assert "has not tried" in brief and "could not build" not in brief
