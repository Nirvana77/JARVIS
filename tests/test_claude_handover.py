"""M12, the brain's side: a request the skill factory declines is handed to a
Claude Code session through the bridge, and what the session asks and says
reaches the owner through JARVIS (PRD/milestone-12-claude-code-learns.md).

The rig is ``test_autonomous_learning``'s, with a factory that says CANNOT and
a fake bridge.
"""

from __future__ import annotations

import asyncio

import pytest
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
        self.cancelled = []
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

    def cancel(self, job_id):
        if self.down:
            raise HandoverUnavailable("connection refused")
        self.cancelled.append(job_id)
        was = any(j["id"] == job_id for j in self._open)
        self._open = [j for j in self._open if j["id"] != job_id]
        return was


def declining(rig, bridge, **learning):
    rig.o.claude_client = FakeClaude(raises=CannotBuild(REASON))
    o = setup(rig, None, **learning)
    o.handover = bridge
    o.handover_state = HandoverState(rig.tmp / "handover.json")
    return o


async def ask_for_calendar(o, consent="yes"):
    """Ask to learn something the factory cannot build. Since 2026-12-18
    nothing goes to Claude Code without a spoken yes: ``consent`` is what the
    owner answers "Shall I hand it to …?" (None: leave it unanswered)."""
    await o.handle("unknown", "learn how to check my calendar", 0.1)
    await until(lambda: not o._jobs)
    if consent is not None and o.handover is not None:
        await until(lambda: o.pending_questions())
        o.stt.feed(consent)
        await o._safe_point()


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
    asyncio.run(ask_for_calendar(o, consent=None))  # nothing to offer, so nothing asked
    assert bridge.started == [] and not o.pending_questions()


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


def test_no_answer_is_not_asked_again_nor_sent_empty(rig):
    """2026-12-30: on the Voice PE every empty answer (the TV) asked her
    question again, after every turn, and the third was sent to her empty,
    so she asked again: a loop. Now it is said once and waits."""
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o)
        await until(lambda: bridge.started)
        bridge.push("j1", "question", "Which one?", qid="q1")
        await until(lambda: o.pending_questions())
        for _ in range(4):
            rig.voice.feed("")
            await o._safe_point()
        for _ in range(5):
            await asyncio.sleep(0)
        assert bridge.answers == []
        assert rig.voice.spoken.count("<claude_asks> Which one?") == 1
        assert o.pending_questions() == ["<claude_asks> Which one?"]
        assert not o._offer_due()
        await o.stop_handovers()
    asyncio.run(go())


@pytest.mark.parametrize("said, answer", [
    ("Tell Edith, yes.", "yes"),
    ("Can't Edith, yes.", "yes"),
    ("Yes.", "Yes"),
    ("Jarvis, tell the Edith that it can wait.", "it can wait"),
])
def test_a_later_answer_goes_to_her(rig, said, answer):
    bridge = FakeBridge()
    o = declining(rig, bridge)
    o.handover.name = "Edith"

    async def go():
        await ask_for_calendar(o)
        await until(lambda: bridge.started)
        bridge.push("j1", "question", "May I turn the TV off?", qid="q1")
        await until(lambda: o.pending_questions())
        rig.voice.feed("")
        await o._safe_point()
        await o.handle("unknown", said, 0.2)
        await until(lambda: bridge.answers)
        await o.stop_handovers()
    asyncio.run(go())
    assert bridge.answers[0][:2] == ("j1", "q1")
    assert bridge.answers[0][2].lower().rstrip(".") == answer.lower()
    assert not o.pending_questions()


def test_an_ordinary_request_is_not_her_answer(rig):
    from jarvis.core.orchestrator import _answer_for_her
    for text in ("Turn on the bedroom light at 100%.", "What time is it?", "Play my gaming playlist."):
        assert _answer_for_her(text, "Edith") is None, text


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


# -- what JARVIS calls it (the owner's idea, 2026-12-16; "Friday" until 2026-12-18, then "Edith") -----------------------------

def _real_lines(o):
    """The rig's persona says "<key>"; these tests need the jarvis persona's words."""
    import tomllib
    from pathlib import Path

    lines = tomllib.loads((Path(__file__).parent.parent / "personas/jarvis/responses.toml").read_text())
    o.persona.line = lambda key, default="": (lines.get(key) or [default])[0]


def _named(o, name):
    _real_lines(o)
    if name is not None:
        o.handover.name = name
    return o


def test_the_lines_use_the_name_it_was_given(rig):
    bridge = FakeBridge()
    o = _named(declining(rig, bridge), "Edith")

    async def go():
        await ask_for_calendar(o)
        await until(lambda: bridge.started)
        bridge.push("j1", "question", "Which calendar do you use?", qid="q1")
        await until(lambda: o.pending_questions())
        assert "Edith" in o.pending_questions()[0]
        rig.voice.feed("the google one")
        await o._safe_point()
        await until(lambda: bridge.answers)
        bridge.push("j1", "done", "I can read your calendar now.")
        await until(lambda: not o._handovers)
    asyncio.run(go())
    said = notices(o) + rig.voice.spoken
    assert any("handed it to Edith" in s for s in said), said
    assert any(s.startswith("Edith has finished") for s in notices(o)), notices(o)
    assert not any("Claude Code" in s or "{name}" in s for s in said), said
    assert bridge.started[0]["name"] == "Edith"


def test_unnamed_it_is_claude_code(rig):
    bridge = FakeBridge()
    o = _named(declining(rig, bridge), None)

    async def go():
        await ask_for_calendar(o)
        await until(lambda: notices(o))
        await o.stop_handovers()
    asyncio.run(go())
    assert "Claude Code" in notices(o)[0] and "{name}" not in notices(o)[0]


def test_the_name_is_a_setting(tmp_path, monkeypatch):
    from jarvis import config as cfg
    from jarvis.factory.handover import build_bridge

    monkeypatch.setenv("JARVIS_BRIDGE_TOKEN", "t")
    p = tmp_path / "config.toml"
    p.write_text('[claude_code]\nenabled = true\nurl = "http://h:1"\nname = "  Edith "\n')
    c = cfg.load_config(p)
    assert c.claude_code.name == "Edith"
    assert build_bridge(c).name == "Edith"
    p.write_text('[claude_code]\nenabled = true\nurl = "http://h:1"\nname = ""\n')
    assert cfg.load_config(p).claude_code.name == "Claude Code"


# -- "how is Edith getting on?" ---------------------------------------------------------------

class ProgressBridge(FakeBridge):
    def __init__(self, job=None, *, down=False, name="Claude Code"):
        super().__init__(down=down)
        self.job = job
        self.name = name

    def progress(self):
        if self.down:
            raise HandoverUnavailable("connection refused")
        return self.job


RUNNING = {"id": "j1", "what": "turn off all my lights", "state": "running", "minutes": 12,
           "last": "The tests are written.", "waiting": False, "blocked": "",
           "work": {"commits": 2, "last_commit": "lights: switch every light", "changed": 0}}


def _progress(rig, bridge, text="how is Claude Code getting on", name=None):
    o = setup(rig, None)
    o.handover = bridge
    o.handover_state = HandoverState(rig.tmp / "handover.json")
    _real_lines(o)
    if name:
        bridge.name = name
    asyncio.run(o._claude_progress(text))
    return rig.voice.spoken[-1]


def test_progress_of_a_running_session(rig):
    said = _progress(rig, ProgressBridge(dict(RUNNING)), name="Edith")
    assert said.startswith("Edith is still learning to turn off all your lights"), said
    for must in ("12 minutes", "2 commits", "switch every light", "The tests are written."):
        assert must in said, (must, said)


def test_progress_says_when_it_waits_for_you(rig):
    said = _progress(rig, ProgressBridge(dict(RUNNING, waiting=True, work={})))
    assert "waiting for your answer" in said


def test_progress_says_when_it_is_stuck(rig):
    said = _progress(rig, ProgressBridge(dict(RUNNING, blocked="Trust this folder?", work={})))
    assert "keyboard" in said


def test_progress_of_a_finished_job(rig):
    job = {"id": "j1", "what": "check my calendar", "state": "done", "minutes": 30, "minutes_ago": 5,
           "last": "I can read your calendar now.", "waiting": False, "blocked": "", "work": {}}
    said = _progress(rig, ProgressBridge(job))
    assert "finished" in said and "I can read your calendar now." in said


def test_progress_with_nothing_handed_over(rig):
    said = _progress(rig, ProgressBridge(None), name="Edith")
    assert "Edith" in said and "nothing" in said.lower()


def test_progress_with_the_bridge_down(rig):
    said = _progress(rig, ProgressBridge(down=True))
    assert "can't reach" in said.lower()


def test_progress_without_a_bridge(rig):
    o = setup(rig, None)
    o.handover = None
    _real_lines(o)
    asyncio.run(o._claude_progress("how is claude code doing"))
    assert "not connected" in rig.voice.spoken[-1].lower()


def test_asking_by_its_name_is_understood(rig):
    """The name is the owner's to choose, so the classifier cannot have been
    trained on it: "how is Edith doing" is caught by name."""
    from jarvis.core.orchestrator import _progress_asked

    for text in ("how is Edith doing", "How's Edith getting on?", "what is edith doing",
                 "Any news from Edith?", "jarvis, how far along is Edith", "check on Edith",
                 "how is the progress", "how's Claude Code doing"):
        assert _progress_asked(text, "Edith"), text
    for text in ("what day is it, friday?", "remind me on friday", "how is the weather",
                 "play friday I'm in love"):
        assert not _progress_asked(text, "Edith"), text


def test_asking_for_its_status_is_understood():
    """2026-12-17, on the laptop: "Hey Jarvis, what is the status of Friday?"
    matched none of the forms, went to the reasoner, and came back as "a day
    of the week". Status, done and finished are how the owner asks too."""
    from jarvis.core.orchestrator import _progress_asked

    for text in ("Hey Jarvis. What is the status of Edith?", "what's the status of edith",
                 "what's Edith's status", "Edith's status", "status of Edith", "Edith status",
                 "status update from Edith", "what is Edith's progress", "is Edith done",
                 "is Edith finished yet", "has Edith finished", "is Edith done yet",
                 "is Edith still working", "what is Edith up to", "what's edith working on"):
        assert _progress_asked(text, "Edith"), text
    for text in ("what is the status of the cluster", "is the washing done", "what's the status",
                 "has the parcel arrived", "is it finished", "status of my order"):
        assert not _progress_asked(text, "Edith"), text


def test_handle_routes_a_progress_question(rig):
    bridge = ProgressBridge(dict(RUNNING), name="Edith")
    o = setup(rig, None)
    o.handover = bridge
    asyncio.run(o.handle("unknown", "how is Edith getting on", 0.1))
    assert rig.voice.spoken[-1].startswith("Edith is still learning")


# -- the owner decides, the owner can stop it (2026-12-18) -------------------------------------
# "When it misheard, it just sent it to Edith without even asking me", and
# "Cancel the request, Edith." did nothing: nothing goes to Claude Code
# without a spoken yes, and "cancel Edith" stops the session.

def test_nothing_is_handed_over_without_a_yes(rig):
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o, consent="no")
        await until(lambda: "<handover_declined>" in rig.voice.spoken + notices(o))
        await o.stop_handovers()
    asyncio.run(go())
    assert bridge.started == []
    assert "<handover_offer>" in rig.voice.spoken


def test_no_answer_is_no(rig):
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o, consent=None)
        await until(lambda: o.pending_questions())
        for _ in range(3):
            o.stt.feed("")
            await o._safe_point()
        await until(lambda: not o._handovers)
    asyncio.run(go())
    assert bridge.started == []


def test_the_offer_says_what_and_who(rig):
    bridge = FakeBridge()
    o = _named(declining(rig, bridge), "Edith")

    async def go():
        await ask_for_calendar(o, consent=None)
        await until(lambda: o.pending_questions())
        offer = o.pending_questions()[0]
        await o.stop_handovers()
        return offer
    offer = asyncio.run(go())
    assert "Edith" in offer and "check your calendar" in offer and offer.endswith("?"), offer


def test_waiting_for_the_yes_does_not_hold_up_the_next_build(rig):
    """The offer waits for a quiet moment and an answer; the learning queue
    must not wait with it."""
    bridge = FakeBridge()
    o = declining(rig, bridge)

    async def go():
        await ask_for_calendar(o, consent=None)
        await until(lambda: o.pending_questions())
        assert not o._jobs  # the job that declined is over
        await o.stop_handovers()
        assert not o._handovers and not o.pending_questions()
    asyncio.run(go())


def test_asking_after_it_again_is_not_a_retry(rig):
    """2026-12-18: the third "What is Edith doing?" counted as the question
    asked again (the last answer must have been wrong), skipped the name,
    and the reasoner's guess "learn what is Edith doing" was built and handed
    to Edith."""
    bridge = ProgressBridge(None, name="Edith")
    o = setup(rig, None)
    o.handover = bridge
    o.handover_state = HandoverState(rig.tmp / "handover.json")
    _real_lines(o)

    async def go():
        for _ in range(3):
            await o._turn("search", "What is Edith doing?", 0.42)
    asyncio.run(go())
    idle = [s for s in rig.voice.spoken if s == "Edith has nothing of mine to work on, sir."]
    assert len(idle) == 3, rig.voice.spoken
    assert not o._jobs and bridge.started == []


CANCELS = ("Cancel the request, Edith.", "cancel Edith", "Hey Jarvis, cancel the request to Edith",
           "stop Edith", "tell Edith to stop", "Edith, stop", "cancel Edith's job", "call off Edith",
           "cancel what Edith is doing", "Edith, cancel that", "stop Edith's work")


def test_cancel_is_understood_by_name():
    from jarvis.core.orchestrator import _cancel_asked

    for text in CANCELS:
        assert _cancel_asked(text, "Edith"), text
    for text in ("cancel the timer", "stop", "cancel", "stop the music", "what is Edith doing",
                 "cancel my meeting on friday", "Edith stopped by"):
        assert not _cancel_asked(text, "Edith"), text


def _cancelling(rig, bridge):
    o = setup(rig, None)
    o.handover = bridge
    o.handover_state = HandoverState(rig.tmp / "handover.json")
    _real_lines(o)
    bridge.name = "Edith"
    return o


def test_cancel_stops_the_running_job(rig):
    bridge = FakeBridge(open_jobs=[{"id": "j1", "device": None}])
    o = _cancelling(rig, bridge)

    async def go():
        await o.resume_handovers()
        assert "j1" in o._handovers
        await o._turn("unknown", "Cancel the request, Edith.", 0.34)
        assert "j1" not in o._handovers
    asyncio.run(go())
    assert bridge.cancelled == ["j1"]
    assert rig.voice.spoken[-1] == "Very well, sir. I've stopped Edith."
    assert o.handover_state.jobs() == {}


def test_cancel_with_nothing_running(rig):
    o = _cancelling(rig, FakeBridge())
    asyncio.run(o._turn("unknown", "cancel Edith", 0.3))
    assert rig.voice.spoken[-1] == "Edith has nothing of mine to work on, sir."


def test_cancel_with_the_bridge_down(rig):
    bridge = FakeBridge(down=True)
    bridge.open_jobs = lambda: (_ for _ in ()).throw(HandoverUnavailable("down"))
    o = _cancelling(rig, bridge)
    asyncio.run(o._turn("unknown", "cancel Edith", 0.3))
    assert rig.voice.spoken[-1] == "I can't reach Edith just now, sir."


def test_cancel_withdraws_an_offer_not_yet_answered(rig):
    bridge = FakeBridge()
    o = _named(declining(rig, bridge), "Edith")

    async def go():
        await ask_for_calendar(o, consent=None)
        await until(lambda: o.pending_questions())
        await o._turn("unknown", "cancel Edith", 0.3)
        await until(lambda: not o._handovers)
        assert not o.pending_questions()
    asyncio.run(go())
    assert bridge.started == []
    assert rig.voice.spoken[-1] == "Very well, sir. I've stopped Edith."


def test_progress_of_a_cancelled_job(rig):
    job = {"id": "j1", "what": "check my calendar", "state": "cancelled", "minutes": 3, "minutes_ago": 2,
           "last": "The owner cancelled it.", "waiting": False, "blocked": "", "work": {}}
    said = _progress(rig, ProgressBridge(job), name="Edith")
    assert said == "You stopped Edith learning to check your calendar 2 minutes ago, sir."

# -- "what is Edith doing?" on the brain that does not hand over -------------------------------
# 2026-12-18: the owner asked "What is Edith doing?" of the dev brain (HAProxy
# sends the watch there whenever it runs). [claude_code] is on in the pod
# only, so the dev brain had no bridge, called the helper "Claude Code", did
# not recognise the name, and took the question for something to learn.

def _named_config(o, **cc):
    import dataclasses
    o.config = dataclasses.replace(o.config, claude_code=dataclasses.replace(o.config.claude_code, **cc))
    return o


def test_what_is_edith_doing_in_every_way_the_owner_says_it():
    from jarvis.core.orchestrator import _progress_asked

    for text in ("What is Edith doing?", "Tell me what Edith is up to", "What's Edith working on",
                 "tell me what Edith is doing", "what Edith is up to", "what is Edith busy with",
                 "what's Edith up to right now", "Jarvis, what is Edith doing at the moment"):
        assert _progress_asked(text, "Edith"), text
    for text in ("tell me what the weather is up to", "what is the cat doing", "tell me a joke"):
        assert not _progress_asked(text, "Edith"), text


def test_the_name_is_known_without_a_bridge_to_hand_over_to(rig):
    o = _named_config(setup(rig, None), name="Edith")
    o.handover = None
    o.helper = None
    _real_lines(o)
    asyncio.run(o.handle("unknown", "What is Edith doing?", 0.1))
    said = rig.voice.spoken[-1]
    assert "Edith" in said and "not connected" in said.lower(), said
    assert not o._jobs  # not taken for something to learn


def test_a_brain_that_does_not_hand_over_can_still_ask_the_bridge(rig):
    """The dev brain leaves [claude_code] off (both would follow the same
    session), but with the bridge's url and token it can still read progress."""
    o = _named_config(setup(rig, None), name="Edith")
    o.handover = None
    o.helper = ProgressBridge(dict(RUNNING), name="Edith")
    asyncio.run(o.handle("unknown", "Tell me what Edith is up to", 0.1))
    assert rig.voice.spoken[-1].startswith("Edith is still learning"), rig.voice.spoken[-1]


def test_the_progress_reader_needs_no_enabled(tmp_path, monkeypatch):
    from jarvis import config as cfg
    from jarvis.factory.handover import build_bridge, build_progress_reader

    monkeypatch.setenv("JARVIS_BRIDGE_TOKEN", "t")
    p = tmp_path / "config.toml"
    p.write_text('[claude_code]\nenabled = false\nurl = "http://h:1"\nname = "Edith"\n')
    c = cfg.load_config(p)
    assert build_bridge(c) is None
    reader = build_progress_reader(c)
    assert reader is not None and reader.name == "Edith"
    p.write_text('[claude_code]\nenabled = false\nname = "Edith"\n')
    assert build_progress_reader(cfg.load_config(p)) is None
    monkeypatch.setenv("JARVIS_BRIDGE_TOKEN", "")  # set, so .env cannot fill it in
    p.write_text('[claude_code]\nurl = "http://h:1"\n')
    assert build_progress_reader(cfg.load_config(p)) is None
