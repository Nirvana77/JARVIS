"""Talking with Edith (2026-12-25, the owner: "a more interactive way between
JARVIS and Edith"), the bridge's side:

1. a message from the owner while the session works is typed into it;
2. a question from the owner is typed in, marked as one, and the session's
   answer (``owner.py reply``, or whatever it ends its turn with) comes
   back as a ``reply``, not as a question to the owner;
3. a message while the session waits in ``ask`` is that answer;
4. a job asked for after another finished today carries what that one did;
5. the brief lets it say more than three things, and tells it how to reply.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from tests.test_claude_bridge import (  # noqa: F401 — fixtures
    REQUEST, TOKEN, _call, bridge, http, owner, serve,
)


def _typed(bridge):
    return [text for _t, text in bridge.launcher.sent]


def test_a_message_is_typed_into_the_running_session(bridge, serve):
    job = bridge.start(REQUEST)
    out = bridge.message(job["id"], "use the google calendar, not outlook")
    assert out == {"answered": False}
    assert _typed(bridge) == [serve.TYPED_PREFIX + "use the google calendar, not outlook"]
    assert bridge.events(job["id"])[-1]["kind"] == "message"


def test_a_question_is_typed_in_as_one(bridge, serve):
    job = bridge.start(REQUEST)
    bridge.message(job["id"], "what are you stuck on?", question=True)
    assert _typed(bridge) == [serve.QUESTION_PREFIX + "what are you stuck on?"]


def test_the_reply_comes_back_as_a_reply(bridge):
    job = bridge.start(REQUEST)
    bridge.message(job["id"], "what are you stuck on?", question=True)
    bridge.reply(job["id"], job["key"], "Nothing, sir. The tests are running.")
    e = bridge.events(job["id"])[-1]
    assert (e["kind"], e["text"]) == ("reply", "Nothing, sir. The tests are running.")


def test_a_turn_ended_after_a_question_is_its_reply_not_a_question(bridge):
    job = bridge.start(REQUEST)
    bridge.message(job["id"], "how are you doing it?", question=True)
    bridge.stopped(job["id"], job["key"], "Through the CalDAV API, sir.\n\nMore: …")
    e = bridge.events(job["id"])[-1]
    assert (e["kind"], e["text"]) == ("reply", "Through the CalDAV API, sir.")
    # and the next stop, with no question owed, is a question again
    bridge.stopped(job["id"], job["key"], "Which calendar?")
    assert bridge.events(job["id"])[-1]["kind"] == "question"


def test_a_message_while_it_waits_in_ask_is_the_answer(bridge):
    job = bridge.start(REQUEST)
    got = []
    t = threading.Thread(target=lambda: got.append(
        bridge.ask(job["id"], job["key"], "Which calendar?", timeout=5)))
    t.start()
    for _ in range(200):
        if any(e["kind"] == "question" for e in bridge.events(job["id"])):
            break
        time.sleep(0.01)
    assert bridge.message(job["id"], "the google one") == {"answered": True}
    t.join(2)
    assert got == ["the google one"]
    assert _typed(bridge) == []


def test_a_message_answers_an_open_stop_question_once(bridge):
    job = bridge.start(REQUEST)
    bridge.stopped(job["id"], job["key"], "Which calendar?")
    q = bridge.events(job["id"])[-1]
    assert bridge.message(job["id"], "google") == {"answered": True}
    bridge.answer(job["id"], q["qid"], "google")  # JARVIS's own answer, later: not typed twice
    assert len(_typed(bridge)) == 1


def test_a_message_to_a_finished_job_is_refused(bridge):
    job = bridge.start(REQUEST)
    bridge.done(job["id"], job["key"], ok=True, text="Done.")
    with pytest.raises(KeyError):
        bridge.message(job["id"], "also do this")


def test_a_job_after_one_finished_today_knows_what_it_did(bridge):
    first = bridge.start(REQUEST)
    bridge.done(first["id"], first["key"], ok=True, text="You can ask me what is on your calendar.")
    bridge.start({"what": "also say tomorrow's first meeting", "heard": "x", "follows": True})
    brief = bridge.launcher.launched[-1][1]
    assert "check my calendar" in brief
    assert first["branch"] in brief
    assert "You can ask me what is on your calendar." in brief


def test_without_follows_or_a_job_today_nothing_is_carried(bridge):
    first = bridge.start(REQUEST)
    bridge.done(first["id"], first["key"], ok=True, text="Done.")
    bridge.start({"what": "turn off my PC", "heard": "x"})
    assert first["branch"] not in bridge.launcher.launched[-1][1]
    bridge.test_clock[0] += 2 * 86_400
    job = bridge.open_jobs()[0]
    bridge.done(job["id"], job["key"], ok=True, text="Done.")


def test_the_brief_tells_how_to_talk(serve):
    job = {"what": "x", "heard": "x", "examples": [], "reason": "r", "worktree": "/w", "branch": "learn-x"}
    brief = serve.brief(job, Path("/repo"))
    assert "owner.py reply" in brief
    assert serve.TYPED_PREFIX.strip() in brief and serve.QUESTION_PREFIX.strip() in brief
    assert "at most three times" not in brief


def test_owner_reply_command(owner):
    assert owner.parse(["reply", "Nothing,", "sir."]) == ("reply", "Nothing, sir.", True)


def test_http_message_and_reply(http, bridge, owner):
    auth = {"Authorization": f"Bearer {TOKEN}"}
    _, job = _call(f"{http}/jobs", "POST", REQUEST, auth)
    status, out = _call(f"{http}/jobs/{job['id']}/message", "POST",
                        {"text": "what are you doing?", "question": True}, auth)
    assert (status, out) == (200, {"answered": False})
    assert _call(f"{http}/jobs/{job['id']}/message", "POST", {"text": "x"})[0] == 401
    key = bridge.job(job["id"])["key"]
    env = {"JARVIS_BRIDGE_URL": http, "JARVIS_BRIDGE_JOB": job["id"], "JARVIS_BRIDGE_KEY": key}
    owner.call(env, "reply", "Writing the tests, sir.")
    _, ev = _call(f"{http}/jobs/{job['id']}/events?after=0", headers=auth)
    assert ev["events"][-1]["kind"] == "reply"


def test_a_question_of_the_owners_leaves_its_own_question_open(bridge):
    job = bridge.start(REQUEST)
    bridge.stopped(job["id"], job["key"], "Which calendar?")
    q = bridge.events(job["id"])[-1]
    assert bridge.message(job["id"], "which ones are there?", question=True) == {"answered": False}
    bridge.answer(job["id"], q["qid"], "google")
    assert len(_typed(bridge)) == 2
