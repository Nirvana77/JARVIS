"""An answer within ten seconds of the transcript reaching JARVIS.

The owner, 2026-12-14: answers took far too long. Every wait in a turn had
its own limit, and they added up: the hold window (20 s from the *last*
fragment, re-armed by each one), the mishearing guess (8 s), reasoning
(15 s), and the persona's rewrite of the reply (30 s, Ollama's default, never
set). Behind them, the cluster's Ollama serves one request at a time and
another app sends it 10-15 s requests.

Now a turn has one deadline, ``[reasoner] answer_within_s`` from when its
first words reached the brain, and every Ollama call in the turn gets only
what is left of it (less ``SPEAK_RESERVE_S`` to say the answer). Out of
time, the plain line is said: "didn't catch that", or the reply unreworded.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time

import pytest
import requests

from jarvis.config import load_config
from jarvis.core import reasoner as reasoner_mod
from jarvis.core.reasoner import MIN_CALL_S, SPEAK_RESERVE_S, Reasoner
from jarvis.remote.server import RemoteLink
from tests.test_reasoning import make_orch


def config_with(**reasoner):
    config = load_config()
    return dataclasses.replace(config, reasoner=dataclasses.replace(config.reasoner, **reasoner))


# -- the reasoner: never past the deadline -------------------------------------


def posting(monkeypatch, *, takes_s=0.0, reply="ok"):
    sent = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": reply}

    def fake_post(url, json, timeout):
        sent.append(timeout)
        if takes_s > timeout:
            time.sleep(timeout)
            raise requests.exceptions.ReadTimeout("slow")
        time.sleep(takes_s)
        return Resp()

    monkeypatch.setattr(reasoner_mod.requests, "post", fake_post)
    return sent


def test_without_a_deadline_the_timeout_is_what_was_asked(monkeypatch):
    sent = posting(monkeypatch)
    r = Reasoner(base_url="http://ollama.test", model="m", timeout=30.0)
    r.generate("sys", "prompt", timeout=8.0)
    assert sent == [8.0]


def test_a_call_gets_only_what_is_left_of_the_turn(monkeypatch):
    sent = posting(monkeypatch)
    r = Reasoner(base_url="http://ollama.test", model="m", timeout=30.0)
    r.deadline = time.monotonic() + 3.0
    r.generate("sys", "prompt", timeout=8.0)
    r.generate("sys", "prompt")                    # the 30 s default, too
    assert all(t <= 3.0 for t in sent) and all(t > 2.5 for t in sent)


def test_with_no_time_left_it_is_not_asked_at_all(monkeypatch):
    sent = posting(monkeypatch)
    r = Reasoner(base_url="http://ollama.test", model="m")
    r.deadline = time.monotonic() + MIN_CALL_S / 2
    with pytest.raises(TimeoutError):
        r.generate("sys", "prompt")
    assert sent == []


# -- the orchestrator: the clock starts with the turn ---------------------------


class LinkSTT:
    """The remote link's side: when the turn's first words arrived."""

    def __init__(self, turn_started):
        self.turn_started = turn_started


def test_the_deadline_counts_from_when_the_first_words_arrived():
    orch = make_orch(config=config_with(answer_within_s=10.0))
    orch.reasoner = Reasoner(base_url="http://ollama.test", model="m")
    held_since = time.monotonic() - 3.0          # held 3 s in the window
    orch.stt = LinkSTT(held_since)
    orch._start_turn_clock()
    assert orch.reasoner.deadline == pytest.approx(held_since + 10.0 - SPEAK_RESERVE_S)


def test_without_a_link_the_turn_starts_now():
    orch = make_orch(config=config_with(answer_within_s=10.0))
    orch.reasoner = Reasoner(base_url="http://ollama.test", model="m")
    before = time.monotonic()
    orch._start_turn_clock()
    assert orch.reasoner.deadline >= before + 10.0 - SPEAK_RESERVE_S


def test_between_turns_there_is_no_deadline():
    orch = make_orch(config=config_with(answer_within_s=10.0))
    orch.reasoner = Reasoner(base_url="http://ollama.test", model="m")
    orch._start_turn_clock()
    orch._end_turn_clock()
    assert orch.reasoner.deadline is None


def test_a_hung_ollama_still_gets_an_answer_in_time(monkeypatch):
    """Ollama busy with another app's 15 s request: the guess, the reasoning
    and the rewrite would have waited 8 + 15 + 30 s. Now the whole turn ends
    inside the budget with the plain line."""
    posting(monkeypatch, takes_s=60.0)
    budget = 2.5
    orch = make_orch(config=config_with(answer_within_s=budget))
    real = Reasoner(base_url="http://ollama.test", model="m")
    real.available = True
    orch.reasoner = real
    started = time.monotonic()
    orch._start_turn_clock()
    asyncio.run(orch.handle("unknown", "what is the capital of france", 0.2))
    took = time.monotonic() - started
    assert took < budget
    assert orch._persona.spoken == ["<unknown>"]


def test_a_quick_ollama_is_not_cut_short(monkeypatch):
    posting(monkeypatch, takes_s=0.05, reply=json.dumps({"answer": "Paris, sir."}))
    orch = make_orch(config=config_with(answer_within_s=10.0))
    real = Reasoner(base_url="http://ollama.test", model="m")
    real.available = True
    orch.reasoner = real
    orch._start_turn_clock()
    asyncio.run(orch.handle("unknown", "what is the capital of france", 0.2))
    assert orch._persona.spoken == ["Paris, sir."]


def test_the_rewrite_is_skipped_when_the_turn_is_out_of_time(monkeypatch):
    from jarvis.core.persona import Persona

    sent = posting(monkeypatch, reply="Indeed, sir.")
    config = load_config()
    r = Reasoner(base_url="http://ollama.test", model="m")
    r.available = True
    persona = Persona.load(config.persona.active, config, r)
    r.deadline = time.monotonic()                      # spent
    assert persona.phrase("The timer is set.") == "The timer is set."
    assert sent == []


# -- the remote link: when the first words arrived ------------------------------


def test_the_link_reports_when_the_held_words_first_arrived():
    link = RemoteLink(load_config(), voder=object())
    link.submit("what time is it", heard_at=123.0)
    assert link.turn_started == 123.0
    link.submit("and the date")
    assert link.turn_started > 123.0


def test_the_hold_window_limit_is_in_the_config():
    config = load_config()
    assert config.addressing.max_hold_ms <= 4000
    assert config.reasoner.answer_within_s == 10.0

