"""M12: the Claude bridge — the service that starts a Claude Code session for
a request the skill factory declined, and carries its questions to JARVIS.

It does not import ``jarvis`` (like the whisper and voder services), so it is
loaded from its file. Git and herdr are behind a launcher, faked here.
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

SERVICE = Path(__file__).resolve().parent.parent / "services" / "claude-bridge"
TOKEN = "brain-secret"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def serve():
    return _load("jarvis_claude_bridge_serve", SERVICE / "serve.py")


@pytest.fixture(scope="module")
def owner():
    return _load("jarvis_claude_bridge_owner", SERVICE / "owner.py")


class FakeLauncher:
    def __init__(self):
        self.launched = []
        self.sent = []
        self.closed = []
        #: what `status` says of a terminal: live/blocked/gone
        self.state = {"live": True, "blocked": ""}

    def status(self, terminal):
        return dict(self.state)

    def launch(self, job, brief, env):
        self.launched.append((job["id"], brief, env))
        return f"t-{job['id']}"

    def send(self, terminal, text):
        self.sent.append((terminal, text))

    def close(self, job):
        self.closed.append(job["id"])
        return True  # the worktree was clean and is gone


REQUEST = {
    "what": "check my calendar",
    "heard": "learn how to check my calendar",
    "examples": ["check my calendar", "what's on my agenda today"],
    "reason": "I have no access to your calendar, sir.",
    "device": "livingroom",
}


@pytest.fixture
def bridge(serve, tmp_path):
    clock = [1_800_000_000.0]
    b = serve.Bridge(
        state_path=tmp_path / "jobs.json", launcher=FakeLauncher(), repo=Path("/repo"),
        url="http://127.0.0.1:8767", max_per_day=2, clock=lambda: clock[0],
    )
    b.test_clock = clock
    return b


# -- starting a job ---------------------------------------------------------------------

def test_a_job_starts_a_session_with_the_brief(bridge):
    job = bridge.start(REQUEST)
    (job_id, brief, env), = bridge.launcher.launched
    assert job_id == job["id"] and job["state"] == "running"
    assert job["branch"].startswith("learn-check-my-calendar")
    for must in (
        "check my calendar", "learn how to check my calendar", "what's on my agenda today",
        "I have no access to your calendar", "CLAUDE.md", "owner.py ask", "owner.py done",
        "Merge branch '" + job["branch"] + "'", "push", "develop", "secret",
    ):
        assert must in brief, must
    assert "force" in brief  # never force-push
    assert env["JARVIS_BRIDGE_JOB"] == job["id"]
    assert env["JARVIS_BRIDGE_KEY"] and env["JARVIS_BRIDGE_KEY"] != TOKEN
    assert env["JARVIS_BRIDGE_URL"] == "http://127.0.0.1:8767"
    assert [e["kind"] for e in bridge.events(job["id"])] == ["started"]


def test_a_note_is_added_to_the_brief(serve):
    job = {"what": "x", "heard": "x", "examples": [], "reason": "r",
           "worktree": "/w", "branch": "learn-x"}
    assert serve.brief(job, Path("/repo"), "This is a rehearsal.").rstrip().endswith("This is a rehearsal.")
    assert "rehearsal" not in serve.brief(job, Path("/repo"))


def test_one_job_at_a_time(bridge, serve):
    bridge.start(REQUEST)
    with pytest.raises(serve.Busy):
        bridge.start(dict(REQUEST, what="read my email"))


def test_the_daily_cap(bridge, serve):
    for what in ("a", "b"):
        job = bridge.start(dict(REQUEST, what=what))
        bridge.done(job["id"], job["key"], ok=True, text="done")
    with pytest.raises(serve.Capped):
        bridge.start(dict(REQUEST, what="c"))
    bridge.test_clock[0] += 86_400
    bridge.start(dict(REQUEST, what="c"))


def test_a_request_needs_what_to_learn(bridge, serve):
    with pytest.raises(ValueError):
        bridge.start(dict(REQUEST, what="  "))


# -- the session's side ---------------------------------------------------------------------

def test_ask_waits_for_the_owners_answer(bridge):
    job = bridge.start(REQUEST)
    got = []
    t = threading.Thread(target=lambda: got.append(
        bridge.ask(job["id"], job["key"], "Which calendar do you use, sir?", timeout=5)))
    t.start()
    for _ in range(200):
        questions = [e for e in bridge.events(job["id"]) if e["kind"] == "question"]
        if questions:
            break
        time.sleep(0.01)
    q, = questions
    assert q["text"] == "Which calendar do you use, sir?"
    assert t.is_alive()
    bridge.answer(job["id"], q["qid"], "the google one")
    t.join(2)
    assert got == ["the google one"]


def test_an_unanswered_ask_times_out_empty(bridge):
    job = bridge.start(REQUEST)
    assert bridge.ask(job["id"], job["key"], "Which one?", timeout=0.05) == ""


def test_tell_and_done_are_events_and_done_closes(bridge):
    job = bridge.start(REQUEST)
    bridge.tell(job["id"], job["key"], "The tests are written.")
    bridge.done(job["id"], job["key"], ok=True, text="I can read your calendar now.")
    kinds = [(e["kind"], e["text"]) for e in bridge.events(job["id"])][1:]
    assert kinds == [("progress", "The tests are written."), ("done", "I can read your calendar now.")]
    assert bridge.job(job["id"])["state"] == "done"
    assert bridge.launcher.closed == [job["id"]]
    assert bridge.open_jobs() == []


def test_a_failure_is_its_own_kind(bridge):
    job = bridge.start(REQUEST)
    bridge.done(job["id"], job["key"], ok=False, text="It needs a password I could not get.")
    assert bridge.events(job["id"])[-1]["kind"] == "failed"


def test_a_wrong_key_is_refused(bridge, serve):
    job = bridge.start(REQUEST)
    with pytest.raises(serve.Forbidden):
        bridge.tell(job["id"], "not-the-key", "hello")


def test_stopping_without_done_asks_the_owner_and_the_answer_is_typed_in(bridge):
    job = bridge.start(REQUEST)
    bridge.stopped(job["id"], job["key"], "I need the calendar's address.\n\nDetails: …")
    q = bridge.events(job["id"])[-1]
    assert q["kind"] == "question" and q["text"] == "I need the calendar's address."
    bridge.answer(job["id"], q["qid"], "it is in my email")
    assert bridge.launcher.sent == [(f"t-{job['id']}", "[JARVIS, from the owner] it is in my email")]


def test_a_question_is_answered_once(bridge):
    """Two brains share data/: a question one of them has answered must not
    be typed into the session again by the other."""
    job = bridge.start(REQUEST)
    bridge.stopped(job["id"], job["key"], "Which one?")
    q = bridge.events(job["id"])[-1]
    bridge.answer(job["id"], q["qid"], "google")
    bridge.answer(job["id"], q["qid"], "google")
    assert len(bridge.launcher.sent) == 1


def test_a_stop_after_done_is_not_a_question(bridge):
    job = bridge.start(REQUEST)
    bridge.done(job["id"], job["key"], ok=True, text="Done.")
    bridge.stopped(job["id"], job["key"], "Merged and pushed.")
    assert bridge.events(job["id"])[-1]["kind"] == "done"


def test_events_after_and_long_poll(bridge):
    job = bridge.start(REQUEST)
    first = bridge.events(job["id"])
    n = first[-1]["n"]
    assert bridge.events(job["id"], after=n) == []
    threading.Timer(0.05, lambda: bridge.tell(job["id"], job["key"], "half way")).start()
    t0 = time.monotonic()
    got = bridge.events(job["id"], after=n, wait=3)
    assert [e["text"] for e in got] == ["half way"]
    assert time.monotonic() - t0 < 2


def test_state_survives_a_restart(bridge, serve):
    job = bridge.start(REQUEST)
    bridge.tell(job["id"], job["key"], "half way")
    again = serve.Bridge(
        state_path=bridge.state_path, launcher=FakeLauncher(), repo=Path("/repo"),
        url="http://127.0.0.1:8767", max_per_day=2, clock=bridge.clock,
    )
    assert [j["id"] for j in again.open_jobs()] == [job["id"]]
    assert [e["text"] for e in again.events(job["id"])][-1] == "half way"
    with pytest.raises(serve.Busy):
        again.start(dict(REQUEST, what="other"))


def test_a_question_left_open_by_a_restart_is_answered_into_the_session(bridge, serve):
    """The bridge restarted while ``owner ask`` was waiting: that call is gone,
    so the answer is typed into the session instead."""
    job = bridge.start(REQUEST)
    threading.Thread(target=bridge.ask, args=(job["id"], job["key"], "Which one?", 0.05)).start()
    for _ in range(200):
        if any(e["kind"] == "question" for e in bridge.events(job["id"])):
            break
        time.sleep(0.01)
    again = serve.Bridge(
        state_path=bridge.state_path, launcher=FakeLauncher(), repo=Path("/repo"),
        url="http://127.0.0.1:8767", max_per_day=2, clock=bridge.clock,
    )
    q = [e for e in again.events(job["id"]) if e["kind"] == "question"][-1]
    again.answer(job["id"], q["qid"], "google")
    assert again.launcher.sent == [(f"t-{job['id']}", "[JARVIS, from the owner] google")]


# -- the watchdog ----------------------------------------------------------------------------

def test_a_session_stuck_at_its_screen_is_said_once(bridge):
    job = bridge.start(REQUEST)
    bridge.launcher.state = {"live": True, "blocked": "trust this folder"}
    bridge.watch_once()
    bridge.watch_once()
    stuck = [e for e in bridge.events(job["id"]) if e["kind"] == "progress"]
    assert len(stuck) == 1 and "trust this folder" in stuck[0]["text"]
    bridge.launcher.state = {"live": True, "blocked": ""}
    bridge.watch_once()
    bridge.launcher.state = {"live": True, "blocked": "trust this folder"}
    bridge.watch_once()  # stuck again later: said again
    assert len([e for e in bridge.events(job["id"]) if e["kind"] == "progress"]) == 2


def test_a_session_that_ended_without_done_fails_the_job(bridge):
    job = bridge.start(REQUEST)
    bridge.launcher.state = {"live": False, "blocked": ""}
    bridge.watch_once()
    assert bridge.events(job["id"])[-1]["kind"] == "failed"
    assert bridge.job(job["id"])["state"] == "failed"


# -- HTTP -----------------------------------------------------------------------------------

@pytest.fixture
def http(serve, bridge):
    server = serve.make_server(bridge, "127.0.0.1", 0, token=TOKEN)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    t.join(2)


def _call(url, method="GET", body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_http_refuses_without_the_token(http):
    assert _call(f"{http}/jobs", "POST", REQUEST)[0] == 401
    assert _call(f"{http}/jobs", "POST", REQUEST, {"Authorization": "Bearer wrong"})[0] == 401


def test_http_end_to_end(http, bridge, owner):
    auth = {"Authorization": f"Bearer {TOKEN}"}
    status, job = _call(f"{http}/jobs", "POST", REQUEST, auth)
    assert status == 201
    assert "key" not in job  # the session's key never goes to the brain
    assert _call(f"{http}/jobs", "POST", REQUEST, auth)[0] == 409
    assert [j["id"] for j in _call(f"{http}/jobs", headers=auth)[1]["jobs"]] == [job["id"]]

    key = bridge.job(job["id"])["key"]
    env = {"JARVIS_BRIDGE_URL": http, "JARVIS_BRIDGE_JOB": job["id"], "JARVIS_BRIDGE_KEY": key}
    got = []
    t = threading.Thread(target=lambda: got.append(owner.call(env, "ask", "Which calendar?")))
    t.start()
    for _ in range(300):
        _, ev = _call(f"{http}/jobs/{job['id']}/events?after=0", headers=auth)
        questions = [e for e in ev["events"] if e["kind"] == "question"]
        if questions:
            break
        time.sleep(0.01)
    assert _call(f"{http}/jobs/{job['id']}/answer", "POST",
                 {"qid": questions[0]["qid"], "text": "google"}, auth)[0] == 200
    t.join(3)
    assert got == ["google"]
    # the session's calls need its key, not the brain's token
    bad = dict(env, JARVIS_BRIDGE_KEY=TOKEN)
    with pytest.raises(SystemExit):
        owner.call(bad, "tell", "x")
    owner.call(env, "done", "I can read your calendar now.")
    _, ev = _call(f"{http}/jobs/{job['id']}/events?after=0", headers=auth)
    assert ev["events"][-1] == {**ev["events"][-1], "kind": "done", "text": "I can read your calendar now."}


def test_owner_cli_failed_flag(owner):
    assert owner.parse(["done", "--failed", "no luck"]) == ("done", "no luck", False)
    assert owner.parse(["done", "all good"]) == ("done", "all good", True)
    assert owner.parse(["ask", "Which", "one?"]) == ("ask", "Which one?", True)


def test_the_stop_hook_reports_the_last_message(owner, tmp_path):
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(json.dumps({"type": "assistant", "message": {
        "content": [{"type": "text", "text": "I need the address.\n\nMore."}]}}) + "\n")
    assert owner.last_message({"transcript_path": str(transcript)}) == "I need the address.\n\nMore."
    assert owner.last_message({"last_assistant_message": "Hi."}) == "Hi."


# -- who may connect at all ---------------------------------------------------------------------

def test_peers_outside_the_allowlist_are_refused(serve):
    allowed = serve.peer_allow(["10.42.0.0/16"])
    assert allowed("10.42.2.35")
    assert allowed("127.0.0.1") and allowed("::1")          # this machine, always
    assert not allowed("192.168.0.20")
    assert not allowed("10.43.0.5")
    assert not allowed("not an address")


def test_a_bad_allowlist_entry_stops_the_bridge(serve):
    with pytest.raises(ValueError):
        serve.peer_allow(["10.42.0.0/33"])


def test_http_refuses_a_peer_it_does_not_allow(serve, bridge):
    """Even with the token: the address is checked before anything else."""
    server = serve.make_server(bridge, "127.0.0.1", 0, token=TOKEN,
                               allow=lambda host: False)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        assert _call(f"{url}/jobs", "POST", REQUEST, {"Authorization": f"Bearer {TOKEN}"})[0] == 403
        assert _call(f"{url}/healthz")[0] == 403
        assert bridge.open_jobs() == []
    finally:
        server.shutdown()
        server.server_close()
        t.join(2)


def test_the_brief_tells_the_session_its_name(serve):
    job = {"what": "x", "heard": "x", "examples": [], "reason": "r",
           "worktree": "/w", "branch": "learn-x", "name": "Edith"}
    assert "Edith" in serve.brief(job, Path("/repo"))
    job["name"] = "Claude Code"
    assert "calls you" not in serve.brief(job, Path("/repo"))


def test_a_job_keeps_the_name_it_was_asked_with(bridge):
    job = bridge.start(dict(REQUEST, name="Edith"))
    assert job["name"] == "Edith"


# -- "how is it getting on?" (the owner's ask, 2026-12-16) ----------------------------------

def test_progress_with_nothing_handed_over(bridge):
    assert bridge.progress() is None


def test_progress_of_a_running_job(bridge, owner):
    bridge.launcher.work = lambda job: {"commits": 2, "last_commit": "lights: switch every light", "changed": 1}
    job = bridge.start(REQUEST)
    bridge.test_clock[0] += 12 * 60
    bridge.tell(job["id"], job["key"], "The tests are written.")
    p = bridge.progress()
    assert p["id"] == job["id"] and p["state"] == "running" and p["what"] == "check my calendar"
    assert p["minutes"] == 12
    assert p["last"] == "The tests are written."
    assert p["waiting"] is False and p["blocked"] == ""
    assert p["work"] == {"commits": 2, "last_commit": "lights: switch every light", "changed": 1}
    assert "key" not in p and "events" not in p


def test_progress_says_it_is_waiting_for_an_answer(bridge):
    job = bridge.start(REQUEST)
    bridge.stopped(job["id"], job["key"], "Which calendar do you use?")
    assert bridge.progress()["waiting"] is True


def test_progress_survives_a_launcher_that_cannot_say(bridge):
    def broken(job):
        raise RuntimeError("git is busy")
    bridge.launcher.work = broken
    bridge.start(REQUEST)
    assert bridge.progress()["work"] == {}


def test_progress_of_the_last_finished_job_that_day(bridge):
    job = bridge.start(REQUEST)
    bridge.test_clock[0] += 30 * 60
    bridge.done(job["id"], job["key"], ok=True, text="I can read your calendar now.")
    bridge.test_clock[0] += 5 * 60
    p = bridge.progress()
    assert p["state"] == "done" and p["last"] == "I can read your calendar now."
    assert p["minutes_ago"] == 5
    bridge.test_clock[0] += 2 * 24 * 3600
    assert bridge.progress() is None, "a job finished days ago is old news"


def test_http_progress(http, bridge):
    auth = {"Authorization": f"Bearer {TOKEN}"}
    assert _call(f"{http}/progress")[0] == 401
    assert _call(f"{http}/progress", headers=auth) == (200, {"job": None})
    _call(f"{http}/jobs", "POST", REQUEST, auth)
    status, body = _call(f"{http}/progress", headers=auth)
    assert status == 200 and body["job"]["what"] == "check my calendar"


# -- the owner calls it off (2026-12-18: "Cancel the request, Edith." did nothing) --------------

def test_cancel_stops_the_session_and_closes_the_job(bridge):
    job = bridge.start(dict(REQUEST))
    assert bridge.cancel(job["id"]) is True
    got = bridge.job(job["id"])
    assert got["state"] == "cancelled" and got["finished"]
    assert bridge.open_jobs() == []
    assert bridge.events(job["id"])[-1]["kind"] == "failed"
    assert bridge.launcher.closed == [job["id"]]
    # a new job may start: the one-at-a-time slot is free again
    bridge.start(dict(REQUEST))


def test_cancel_of_a_finished_job_changes_nothing(bridge):
    job = bridge.start(dict(REQUEST))
    bridge.done(job["id"], bridge.job(job["id"])["key"], ok=True, text="done")
    assert bridge.cancel(job["id"]) is False
    assert bridge.job(job["id"])["state"] == "done"


def test_cancel_ends_a_question_the_session_is_waiting_on(bridge):
    job = bridge.start(dict(REQUEST))
    key = bridge.job(job["id"])["key"]
    got = []
    t = threading.Thread(target=lambda: got.append(bridge.ask(job["id"], key, "Which one?", timeout=5)))
    t.start()
    for _ in range(300):
        if any(e["kind"] == "question" for e in bridge.events(job["id"])):
            break
        time.sleep(0.01)
    bridge.cancel(job["id"])
    t.join(2)
    assert got == [""] and not t.is_alive()


def test_progress_after_a_cancel(bridge):
    job = bridge.start(dict(REQUEST))
    bridge.cancel(job["id"])
    assert bridge.progress()["state"] == "cancelled"


def test_http_cancel(http, bridge):
    auth = {"Authorization": f"Bearer {TOKEN}"}
    _, job = _call(f"{http}/jobs", "POST", REQUEST, auth)
    assert _call(f"{http}/jobs/{job['id']}/cancel", "POST", {}, {})[0] == 401
    assert _call(f"{http}/jobs/{job['id']}/cancel", "POST", {}, auth) == (200, {"cancelled": True})
    assert _call(f"{http}/jobs/{job['id']}/cancel", "POST", {}, auth) == (200, {"cancelled": False})
    assert _call(f"{http}/jobs/nope/cancel", "POST", {}, auth)[0] == 404
