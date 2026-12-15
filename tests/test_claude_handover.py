"""M12, the brain's side: a request the skill factory declines is handed to a
Claude Code session through the bridge, and what the session asks and says
reaches the owner through JARVIS (PRD/milestone-12-claude-code-learns.md).

The rig is ``test_autonomous_learning``'s, with a factory that says CANNOT and
a fake bridge.
"""

from __future__ import annotations

import asyncio
import threading
import time

from jarvis.factory.build import CannotBuild
from jarvis.factory.handover import HandoverState, HandoverUnavailable
from tests.test_autonomous_learning import setup
from tests.test_background_learning import FakeClaude, rig, until  # noqa: F401 — `rig` is a fixture

REASON = "I have no access to your calendar, sir."


class FakeBridge:
    """The bridge client: sync, called from worker threads. ``push`` adds
    events; ``events`` waits for one up to ``wait`` (capped short here)."""

    def __init__(self, *, down=False, open_jobs=()):
        self.down = down
        self.started = []
        self.answers = []
        self._events = {}
        self._open = list(open_jobs)
        self._cond = threading.Condition()
        self.polls = 0

    def start(self, request):
        if self.down:
            raise HandoverUnavailable("connection refused")
        self.started.append(request)
        job = {"id": "j1", "branch": "learn-check-my-calendar-j1", "device": request.get("device")}
        self._events.setdefault("j1", [{"n": 1, "kind": "started", "text": "working"}])
        return job

    def open_jobs(self):
        return list(self._open)

    def push(self, job_id, kind, text, **extra):
        with self._cond:
            evs = self._events.setdefault(job_id, [])
            evs.append({"n": len(evs) + 1, "kind": kind, "text": text, **extra})
            self._cond.notify_all()

    def events(self, job_id, after=0, wait=0.0):
        self.polls += 1
        deadline = time.monotonic() + min(wait, 0.2)
        with self._cond:
            while True:
                got = [e for e in self._events.get(job_id, []) if e["n"] > after]
                if got or time.monotonic() >= deadline:
                    return got
                self._cond.wait(0.02)

    def answer(self, job_id, qid, text):
        self.answers.append((job_id, qid, text))


def declining(rig, bridge, **learning):
    rig.o.claude_client = FakeClaude(raises=CannotBuild(REASON))
    o = setup(rig, None, **learning)
    o.handover = bridge
    o.handover_state = HandoverState(rig.tmp / "handover.json")
    return o


async def ask_for_calendar(o):
    await o.handle("unknown", "learn how to check my calendar", 0.1)
    await until(lambda: not o._jobs)


def notices(o):
    return [n[0] for n in o._notices]


# -- the hand-over ---------------------------------------------------------------------------

def test_a_declined_build_goes_to_claude_code(rig):
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o)
        await until(lambda: bridge.started)
        await until(lambda: notices(o))
        assert notices(o) == ["<handed_over>"]
        await o.stop_handovers()
    asyncio.run(go())

    req, = bridge.started
    assert req["what"] == "check my calendar"
    assert req["heard"] == "learn how to check my calendar"
    assert "check my calendar" in req["examples"]
    assert req["reason"] == REASON
    assert not any("can't learn" in s.lower() for s in rig.voice.spoken)


def test_with_the_bridge_down_the_old_decline_stands(rig):
    o = declining(rig, FakeBridge(down=True))

    async def go():
        await ask_for_calendar(o)
        await until(lambda: notices(o))
    asyncio.run(go())
    assert notices(o) == [f"I can't learn that one, sir. {REASON}"]


def test_without_a_bridge_the_old_decline_stands(rig):
    o = declining(rig, None)
    asyncio.run(ask_for_calendar(o))
    assert notices(o) == [f"I can't learn that one, sir. {REASON}"]


def test_a_build_that_fails_otherwise_is_not_handed_over(rig):
    """Only CANNOT goes to Claude Code: a build that broke is the factory's."""
    bridge = FakeBridge()
    rig.o.claude_client = FakeClaude(raises=RuntimeError("boom"))
    o = setup(rig, None)
    o.handover = bridge
    o.handover_state = HandoverState(rig.tmp / "handover.json")
    asyncio.run(ask_for_calendar(o))
    assert bridge.started == []


# -- talking through JARVIS ---------------------------------------------------------------------

def test_its_question_is_asked_and_the_answer_goes_back(rig):
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o)
        await until(lambda: bridge.started)
        bridge.push("j1", "question", "Which calendar do you use?", qid="q1")
        await until(lambda: o.pending_questions())
        assert o.pending_questions() == ["<claude_asks> Which calendar do you use?"]
        rig.voice.feed("the google one")
        await o._safe_point()
        await until(lambda: bridge.answers)
        await o.stop_handovers()
    asyncio.run(go())
    assert bridge.answers == [("j1", "q1", "the google one")]
    assert "<claude_asks> Which calendar do you use?" in rig.voice.spoken


def test_no_answer_is_asked_again_then_sent_empty(rig):
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o)
        await until(lambda: bridge.started)
        bridge.push("j1", "question", "Which one?", qid="q1")
        await until(lambda: o.pending_questions())
        for _ in range(3):
            rig.voice.feed("")
            await o._safe_point()
        await until(lambda: bridge.answers)
        await o.stop_handovers()
    asyncio.run(go())
    assert bridge.answers == [("j1", "q1", "")]


def test_progress_and_the_result_are_notices(rig):
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o)
        await until(lambda: bridge.started)
        bridge.push("j1", "progress", "The tests are written.")
        bridge.push("j1", "done", "I can read your calendar now.")
        await until(lambda: len(notices(o)) == 3)
        await until(lambda: not o._handovers)
    asyncio.run(go())
    assert notices(o) == [
        "<handed_over>",
        "<claude_says> The tests are written.",
        "<claude_done> I can read your calendar now.",
    ]
    assert o.handover_state.jobs() == {}


def test_a_failure_is_said(rig):
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o)
        await until(lambda: bridge.started)
        bridge.push("j1", "failed", "It needs a password.")
        await until(lambda: not o._handovers)
    asyncio.run(go())
    assert notices(o)[-1] == "<claude_failed> It needs a password."


# -- a brain that restarted ----------------------------------------------------------------------

def test_a_restarted_brain_picks_up_where_it_left_off(rig):
    bridge = FakeBridge(open_jobs=[{"id": "j1", "device": None}])
    for kind, text in (("started", "s"), ("progress", "old news"), ("progress", "new news")):
        bridge.push("j1", kind, text)
    o = declining(rig, bridge)
    o.handover_state.set("j1", after=2, device=None)  # it had passed on "old news"

    async def go():
        await o.resume_handovers()
        await until(lambda: notices(o))
        await o.stop_handovers()
    asyncio.run(go())
    assert notices(o) == ["<claude_says> new news"]


def test_resume_with_the_bridge_down_is_quiet(rig):
    o = declining(rig, FakeBridge(down=True))
    o.handover.open_jobs = lambda: (_ for _ in ()).throw(HandoverUnavailable("down"))
    asyncio.run(o.resume_handovers())
    assert notices(o) == [] and not o._handovers


# -- threads ---------------------------------------------------------------------------------------

def test_no_thread_is_left_behind(rig):
    before = set(threading.enumerate())
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o)
        await until(lambda: bridge.started)
        await asyncio.sleep(0.3)
        await o.stop_handovers()
    asyncio.run(go())
    deadline = time.monotonic() + 2
    while set(threading.enumerate()) - before and time.monotonic() < deadline:
        time.sleep(0.05)
    assert set(threading.enumerate()) - before == set()
