"""Asking JARVIS to learn something, said the way a person says it.

The owner, 2026-12-14, after a test in which "learn how to check my
calendar" got "Did you mean 'learn how to check the cluster status'?" and
"teach yourself how to check my calendar" got "I didn't catch that": only
"I want to teach you something" worked. The goal is for him to feel as
normal as possible. So a request to learn that says *what* to learn is
taken at its word, whatever the classifier made of it and with no reasoner:

- he says, in his own words, what he will learn ("Very well, sir. I shall
  learn to check your calendar.") and builds it in the background, kept
  without "Shall I keep it?", like a skill he decided to build himself;
- if he can do it already, he says so and does it;
- a request with nothing to learn in it ("I want to teach you something")
  is still the dialog that asks for a name and an example.

The rig is ``test_autonomous_learning``'s.
"""

from __future__ import annotations

import asyncio
import threading
import tomllib
from pathlib import Path

import pytest

from jarvis.core.orchestrator import _learn_asked, _yours
from jarvis.nlu.classifier import Prediction
from tests.test_autonomous_learning import settle, setup
from tests.test_background_learning import (  # noqa: F401 — `rig` is a fixture
    FakeClaude,
    keep_questions,
    rig,
    spoken,
    until,
)

ROOT = Path(__file__).resolve().parent.parent


# -- what counts as a request to learn ------------------------------------------------

@pytest.mark.parametrize("said", [
    "learn how to check my calendar",
    "Learn to check my calendar.",
    "Can you learn how to check my calendar?",
    "could you please learn to check my calendar",
    "teach yourself how to check my calendar",
    "Teach yourself to check my calendar, please.",
    "I want you to learn how to check my calendar",
    "I'd like you to learn to check my calendar",
    "I would like you to learn how to check my calendar",
    "you should learn how to check my calendar",
    "Let me teach you how to check my calendar",
    "I want to teach you how to check my calendar",
    "No, that's not what I meant. Learn how to check my calendar.",
    "no, learn how to check my calendar",
    "okay, learn how to check my calendar",
    "learn how to check my calendar by yourself",
    "learn how to check my calendar for me",
])
def test_a_request_to_learn_says_what(said):
    assert _learn_asked(said) == "check my calendar"


@pytest.mark.parametrize("said", [
    "I want to teach you something",
    "learn a new skill",
    "can you learn a new skill",
    "How do I learn to juggle?",
    "I want to learn to cook",
    "what is machine learning",
    "find out how to get to the station",
    "learn",
    "teach yourself",
    "can you learn",
    "learn how to",
    "search black holes",
])
def test_anything_else_is_not(said):
    assert _learn_asked(said) is None


def test_he_says_it_back_as_yours():
    assert _yours("check my calendar") == "check your calendar"
    assert _yours("tell me what I have planned") == "tell you what you have planned"
    assert _yours("read mine aloud") == "read yours aloud"
    assert _yours("roll a die") == "roll a die"


def test_the_personas_have_the_lines():
    for persona in ("jarvis", "plain"):
        lines = tomllib.loads((ROOT / "personas" / persona / "responses.toml").read_text())
        assert all("{what}" in s for s in lines["learning_asked"]), persona
        assert lines["already_known"], persona


# -- asked: built at once -----------------------------------------------------------------

def _spec_seen(rig):
    seen = []
    original = rig.o.claude_client.generate_skill

    def spy(spec, existing, feedback=None):
        seen.append(spec)
        return original(spec, existing, feedback)

    rig.o.claude_client.generate_skill = spy
    return seen


def test_learn_how_to_builds_it_without_a_dialog(rig):
    o = setup(rig, None)  # no reasoner: nothing here needs one
    seen = _spec_seen(rig)
    asked = []

    async def ask(prompt):
        asked.append(prompt)
        return ""

    o._ask = ask

    async def go():
        await o.handle("unknown", "learn how to roll a die", 0.1)
        assert rig.voice.spoken == ["<learning_asked>"]
        assert o.learning_names() == {"roll_a_die"}
        await settle(rig)
    asyncio.run(go())

    assert asked == []
    assert keep_questions(rig) == []
    assert "roll_a_die" in o.registry.names()
    spec = seen[0]
    assert (spec.name, spec.description, spec.examples) == ("roll_a_die", "roll a die", ["roll a die"])
    assert [(r["name"], r["status"]) for r in o.learning.state.requests_today()] == [("roll_a_die", "built")]


def test_whatever_the_classifier_guessed(rig):
    """"learn how to check my calendar" was guessed as the cluster-status skill."""
    o = setup(rig, None)
    calls = []
    original = o.registry.dispatch
    o.registry.dispatch = lambda label, params: calls.append(label) or original(label, params)

    async def go():
        await o.handle("search", "Can you learn to roll a die?", 0.9)
        await settle(rig)
    asyncio.run(go())
    assert "roll_a_die" in o.registry.names()
    assert "search" not in calls
    assert "<learning_asked>" in rig.voice.spoken


def test_after_a_no(rig):
    o = setup(rig, None)

    async def go():
        await o.handle("correction", "No, that's not what I meant. Learn how to roll a die.", 0.9)
        await settle(rig)
    asyncio.run(go())
    assert "roll_a_die" in o.registry.names()


def test_asked_is_not_held_back_by_auto_build(rig):
    """``auto_build`` is about building what nobody asked for."""
    o = setup(rig, None, auto_build=False)

    async def go():
        await o.handle("unknown", "teach yourself to roll a die", 0.1)
        await settle(rig)
    asyncio.run(go())
    assert "roll_a_die" in o.registry.names()


def test_a_permission_still_waits_for_a_yes(rig):
    rig.o.claude_client = FakeClaude(perms='{"pure", "net"}')
    o = setup(rig, None)

    async def go():
        await o.handle("unknown", "learn how to roll a die", 0.1)
        await until(lambda: o.pending_questions())
        assert "net access" in o.pending_questions()[0]
        await o.cancel_learning()
    asyncio.run(go())


def test_with_learning_off_he_says_so(rig):
    o = setup(rig, None, enabled=False)
    asyncio.run(o.handle("unknown", "learn how to roll a die", 0.1))
    assert rig.voice.spoken[-1] == "<learning_off>" and not o._jobs


def test_without_a_factory_he_says_so(rig):
    o = setup(rig, None)
    o.claude_client = None
    asyncio.run(o.handle("unknown", "learn how to roll a die", 0.1))
    assert "factory" in rig.voice.spoken[-1].lower() and not o._jobs


def test_the_same_request_twice_is_not_built_twice(rig):
    rig.o.claude_client = FakeClaude(block=True)
    o = setup(rig, None)

    async def go():
        await o.handle("unknown", "learn how to roll a die", 0.1)
        await o.handle("unknown", "can you learn how to roll a die", 0.1)
        assert rig.voice.spoken[-1] == "<already_learning>"
        assert o.learning_names() == {"roll_a_die"}
        rig.o.claude_client.gate.set()
        await o.cancel_learning()
    asyncio.run(go())


def test_the_daily_cap_still_holds(rig):
    o = setup(rig, None, max_builds_per_day=0)
    asyncio.run(o.handle("unknown", "learn how to roll a die", 0.1))
    assert rig.voice.spoken[-1] == "<learn_limit>" and not o._jobs


# -- asked for what he can do already ------------------------------------------------------

class _SureNLU:
    """A classifier whose answers carry a similarity, like the real one's."""

    def __init__(self, mapping):
        self.mapping = mapping

    def predict(self, text):
        label, conf, _ = self.mapping.get(text, ("unknown", 0.1, 0.3))
        return label, conf

    def explain(self, text):
        label, conf, sim = self.mapping.get(text, ("unknown", 0.1, 0.3))
        return Prediction(label, conf, [(label, conf)], sim)


def test_what_he_can_do_already_he_does(rig):
    o = setup(rig, None)
    o.nlu = _SureNLU({"search black holes": ("search", 0.9, 0.95)})
    calls = []
    original = o.registry.dispatch
    o.registry.dispatch = lambda label, params: calls.append(label) or original(label, params)

    asyncio.run(o.handle("unknown", "learn how to search black holes", 0.1))
    assert rig.voice.spoken[0] == "<already_known>"
    assert calls == ["search"]
    assert not o._jobs


def test_a_weak_likeness_is_not_knowing_how(rig):
    """"check my calendar" was recall at 0.67, similarity 0.42: the notes are
    not a calendar."""
    o = setup(rig, None)
    o.nlu = _SureNLU({"roll a die": ("search", 0.67, 0.42)})

    async def go():
        await o.handle("unknown", "learn how to roll a die", 0.1)
        await settle(rig)
    asyncio.run(go())
    assert "<already_known>" not in rig.voice.spoken
    assert "roll_a_die" in o.registry.names()


def test_a_meta_action_is_not_a_skill_he_knows(rig):
    o = setup(rig, None)
    o.nlu = _SureNLU({"roll a die": ("teach", 0.95, 0.95)})

    async def go():
        await o.handle("unknown", "learn how to roll a die", 0.1)
        await settle(rig)
    asyncio.run(go())
    assert "<already_known>" not in rig.voice.spoken
    assert "roll_a_die" in o.registry.names()


# -- nothing to learn named: the dialog, as before ----------------------------------------

def test_a_bare_request_to_teach_is_still_the_dialog(rig):
    o = setup(rig, None)
    rig.voice.feed("", "")  # no name, twice: he gives up

    asyncio.run(o.handle("teach", "I want to teach you something", 0.9))
    assert "What should I call this skill?" in rig.voice.spoken
    assert not o._jobs


# -- threads -------------------------------------------------------------------------------

def test_no_thread_is_left_behind(rig):
    before = set(threading.enumerate())
    o = setup(rig, None)

    async def go():
        await o.handle("unknown", "learn how to roll a die", 0.1)
        await settle(rig)
    asyncio.run(go())
    assert set(threading.enumerate()) - before == set()
