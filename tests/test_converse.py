"""M10 part B: a text turn from Home Assistant (``POST /converse``).

The Voice PE hears "Hey Jarvis", Home Assistant transcribes what follows and
hands the text to JARVIS; JARVIS answers in text, and Home Assistant speaks
it (PRD/milestone-10-hey-jarvis-voice-pe.md, part B).

- The request is **one turn of the real orchestrator**, as device
  ``voice-pe``: a room of its own, with no microphone or speaker of its
  own, whose lines are collected as text instead of spoken.
- It takes the floor like any room (M11): during another room's
  conversation it waits ("One moment, sir."), and the same words heard by
  the laptop's wake word in the same room are one turn, not two.
- A turn that ends in a question keeps the conversation open
  (``continue_conversation``), and the answer comes as the next call.
- A turn still running at the time limit answers that it is working on it.
- ``/converse`` has its own bearer token, not the Alertmanager one.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace

from jarvis.attention.hooks import Hooks
import jarvis.remote.server as server_mod
from jarvis.remote.server import BUSY, CONVERSE_DEVICE, HOLDING
from tests.remote_harness import Brain, FakeRegistry, FakeTranscriber, make_config
from tests.test_rooms import ROOM, ROOM_TOKEN, WATCH, WATCH_TOKEN, device, speech_of

CONVERSE_TOKEN = "c-s3cret"
HOOK_TOKEN = "h-s3cret"


def run(coro):
    return asyncio.run(coro)


def config(tmp_path, **kw):
    return replace(make_config(tmp_path, **kw), edge_tokens={WATCH: WATCH_TOKEN, ROOM: ROOM_TOKEN})


class AskingRegistry(FakeRegistry):
    """A skill that answers with a question, the way a dialog does."""

    def dispatch(self, label, params):
        self.calls.append((label, params))
        if label == "search":
            return "Black holes or neutron stars, sir?"
        return f"done:{label}"


class SlowRegistry(FakeRegistry):
    def __init__(self, seconds):
        super().__init__()
        self.seconds = seconds

    def dispatch(self, label, params):
        time.sleep(self.seconds)
        return super().dispatch(label, params)


# -- the HTTP side: Hooks ----------------------------------------------------


def _http(method, url, body=None, headers=None):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _with_hooks(tmp_path, fn, *, converse=None, converse_token=CONVERSE_TOKEN):
    calls = []

    async def fake_converse(text, *, device_id, conversation_id):
        calls.append((text, device_id, conversation_id))
        return {"speech": f"you said {text}", "continue_conversation": False,
                "conversation_id": conversation_id}

    async def main():
        hooks = Hooks(token=HOOK_TOKEN, on_alerts=lambda body: None, audio_dir=tmp_path,
                      host="127.0.0.1", port=0, converse=converse or fake_converse,
                      converse_token=converse_token)
        await hooks.start()
        try:
            return await asyncio.to_thread(fn, f"http://127.0.0.1:{hooks.port}")
        finally:
            await hooks.stop()

    return asyncio.run(main()), calls


def _post(base, body, token=CONVERSE_TOKEN):
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    return _http("POST", base + "/converse", data, headers)


def test_converse_needs_its_own_token(tmp_path):
    body = {"text": "what time is it", "conversation_id": "c1"}

    def calls(base):
        return [_post(base, body, token=None)[0], _post(base, body, token="wrong")[0],
                _post(base, body, token=HOOK_TOKEN)[0], _post(base, body)[0]]

    codes, got = _with_hooks(tmp_path, calls)
    assert codes == [401, 401, 401, 200]
    assert got == [("what time is it", CONVERSE_DEVICE, "c1")]


def test_no_converse_token_configured_refuses_every_call(tmp_path):
    codes, got = _with_hooks(
        tmp_path, lambda base: [_post(base, {"text": "hi"}, token="")[0],
                                _post(base, {"text": "hi"}, token="anything")[0]],
        converse_token="",
    )
    assert codes == [401, 401] and got == []


def test_converse_answers_with_json(tmp_path):
    (status, raw), got = _with_hooks(
        tmp_path, lambda base: _post(base, {"text": "what time is it", "conversation_id": "c9"})
    )
    assert status == 200
    assert json.loads(raw) == {"speech": "you said what time is it",
                               "continue_conversation": False, "conversation_id": "c9"}


def test_converse_rejects_a_bad_body(tmp_path):
    def calls(base):
        return [
            _post(base, b"not json")[0],
            _post(base, {"conversation_id": "c1"})[0],          # no text
            _post(base, {"text": "   "})[0],                     # nothing in it
            _post(base, {"text": "hi", "device_id": "../etc"})[0],
        ]

    codes, got = _with_hooks(tmp_path, calls)
    assert codes == [400, 400, 400, 400] and got == []


def test_a_refused_converse_is_a_400_not_a_crash(tmp_path):
    async def refuse(text, *, device_id, conversation_id):
        raise ValueError("that is a real edge")

    (status, raw), _ = _with_hooks(tmp_path, lambda base: _post(base, {"text": "hi", "device_id": "watch"}),
                                   converse=refuse)
    assert status == 400


def test_a_slow_converse_is_not_cut_off_by_the_header_timeout(tmp_path):
    """The listener gives a request 10 s to arrive; the answer may take longer
    than that (the turn's own limit is 25 s)."""
    import jarvis.attention.hooks as hooks_module

    async def slow(text, *, device_id, conversation_id):
        await asyncio.sleep(0.6)
        return {"speech": "done", "continue_conversation": False, "conversation_id": None}

    old = hooks_module._HEADER_TIMEOUT_S
    hooks_module._HEADER_TIMEOUT_S = 0.3
    try:
        (status, raw), _ = _with_hooks(tmp_path, lambda base: _post(base, {"text": "hi"}),
                                       converse=slow)
    finally:
        hooks_module._HEADER_TIMEOUT_S = old
    assert status == 200 and json.loads(raw)["speech"] == "done"


def test_alerts_still_work_beside_converse(tmp_path):
    def calls(base):
        return [_http("POST", base + "/alerts", b"{}", {"Authorization": f"Bearer {HOOK_TOKEN}"})[0],
                _http("POST", base + "/alerts", b"{}", {"Authorization": f"Bearer {CONVERSE_TOKEN}"})[0]]

    codes, _ = _with_hooks(tmp_path, calls)
    assert codes == [200, 401], "each caller has its own secret"


# -- the brain side: RemoteServer.converse -----------------------------------


def test_one_turn_returns_what_jarvis_said_in_it(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                              conversation_id="c1")
            assert out["speech"] == "done:search"
            assert out["continue_conversation"] is False
            assert out["conversation_id"] == "c1"
            assert [c[0] for c in brain.registry.calls] == ["search"]
        finally:
            await brain.stop()

    run(scenario())


def test_a_converse_turn_is_the_voice_pe_s_own(tmp_path):
    """Its memory, its interaction log and its learning are kept under
    ``voice-pe``, as the watch's are under ``watch``."""
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            await brain.server.converse("open github", device_id=CONVERSE_DEVICE, conversation_id=None)
            assert brain.link.device_id == CONVERSE_DEVICE
            assert CONVERSE_DEVICE in brain.server.rooms(), "it is a room: the living room"
            assert brain.server.owner_room() == CONVERSE_DEVICE
        finally:
            await brain.stop()

    run(scenario())


def test_converse_will_not_speak_as_a_real_edge(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            try:
                await brain.server.converse("open github", device_id=WATCH, conversation_id=None)
            except ValueError:
                pass
            else:
                raise AssertionError("a /converse caller must not take the watch's name")
            assert brain.registry.calls == []
        finally:
            await brain.stop()

    run(scenario())


def test_a_question_keeps_the_conversation_open_and_the_answer_comes_next(tmp_path):
    async def scenario():
        b = Brain(config(tmp_path, follow_up_s=4.0))
        b.orchestrator.registry = b.registry = AskingRegistry()
        brain = await b.start()
        try:
            first = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                                conversation_id="c1")
            assert first["speech"] == "Black holes or neutron stars, sir?"
            assert first["continue_conversation"] is True
            # Home Assistant reopens the mic with no wake word; the reply is
            # the next call, inside JARVIS's own follow-up window.
            second = await brain.server.converse("open github", device_id=CONVERSE_DEVICE,
                                                 conversation_id="c1")
            assert second["speech"] == "done:open_app"
            assert second["continue_conversation"] is False
            assert [c[0] for c in brain.registry.calls] == ["search", "open_app"]
        finally:
            await brain.stop()

    run(scenario())


def test_converse_during_the_watch_s_conversation_waits_its_turn(tmp_path, monkeypatch):
    """A request of its own, made after ONE_WAKE_S: within it, it would be
    the watch's request heard twice (the watch is on the owner's wrist)."""
    monkeypatch.setattr(server_mod, "ONE_WAKE_S", 0.2)

    async def scenario():
        brain = await Brain(
            config(tmp_path, follow_up_s=1.5),
            transcriber=FakeTranscriber("Jarvis, search black holes"),
        ).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN) as watch:
                await watch.say()
                await speech_of(watch)
                standby_line = asyncio.ensure_future(speech_of(watch, timeout=15))
                await asyncio.sleep(0.3)
                # The watch's follow-up window is still open: the Voice PE
                # waits for the floor, and then gets its answer (and only
                # that: Home Assistant speaks the final answer, no aside).
                out = await brain.server.converse("open github", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=15)
                assert out["speech"] == "done:open_app"
                assert [c[0] for c in brain.registry.calls] == ["search", "open_app"]
                await standby_line
        finally:
            await brain.stop()

    run(scenario())


def test_a_converse_that_never_gets_the_floor_says_so_and_is_dropped(tmp_path, monkeypatch):
    """Nobody hears an answer after Home Assistant stopped waiting, so the
    request must not run then either (lights going off a minute later)."""
    monkeypatch.setattr(server_mod, "ONE_WAKE_S", 0.2)

    async def scenario():
        brain = await Brain(
            config(tmp_path, follow_up_s=4.0),
            transcriber=FakeTranscriber("Jarvis, search black holes"),
        ).start()
        try:
            async with device(brain, WATCH, WATCH_TOKEN) as watch:
                await watch.say()
                await speech_of(watch)
                standby_line = asyncio.ensure_future(speech_of(watch, timeout=15))
                await asyncio.sleep(0.3)
                out = await brain.server.converse("open github", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=1.0)
                assert out["speech"] == BUSY and out["continue_conversation"] is False
                await standby_line
                await asyncio.sleep(0.5)
                assert [c[0] for c in brain.registry.calls] == ["search"], "not run later"
        finally:
            await brain.stop()

    run(scenario())


def test_the_same_words_through_the_laptop_and_the_voice_pe_are_one_turn(tmp_path):
    """Both are in the living room and both wake on "Hey Jarvis"."""
    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Hey Jarvis, search black holes"),
        ).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await room.expect("heard")
                await asyncio.sleep(0.15)  # the laptop's copy took the floor
                out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=5)
                assert out["speech"] == "" and out["continue_conversation"] is False
                await speech_of(room)
                assert [c[0] for c in brain.registry.calls] == ["search"], "one turn, not two"
        finally:
            await brain.stop()

    run(scenario())


def test_a_turn_past_the_time_limit_says_it_is_working_on_it(tmp_path):
    async def scenario():
        b = Brain(config(tmp_path))
        b.orchestrator.registry = b.registry = SlowRegistry(1.5)
        brain = await b.start()
        try:
            out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                              conversation_id=None, timeout_s=0.5)
            assert out["speech"] == HOLDING
            assert out["continue_conversation"] is False
            await asyncio.sleep(1.5)  # let the turn finish before stopping
        finally:
            await brain.stop()

    run(scenario())


def test_a_slow_turn_in_a_text_room_does_not_think_aloud(tmp_path):
    """On the watch "Bear with me, sir." fills the wait as it happens. Home
    Assistant speaks only the whole answer, at the end, where the filler is
    just a prefix ("Bear with me, sir. Heads."): a text room gets none."""
    async def scenario():
        b = Brain(config(tmp_path))
        b.orchestrator.registry = b.registry = SlowRegistry(1.0)
        brain = await b.start()
        try:
            out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                              conversation_id=None, timeout_s=5)
            assert out["speech"] == "done:search"
        finally:
            await brain.stop()

    run(scenario())


def test_converse_calls_one_at_a_time(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path, follow_up_s=2.0)).start()
        try:
            a, b = await asyncio.gather(
                brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                      conversation_id=None),
                brain.server.converse("open github", device_id=CONVERSE_DEVICE,
                                      conversation_id=None),
            )
            assert {a["speech"], b["speech"]} == {"done:search", "done:open_app"}
        finally:
            await brain.stop()

    run(scenario())


def test_converse_adds_no_threads(tmp_path):
    async def scenario():
        brain = await Brain(config(tmp_path)).start()
        try:
            for text in ("search black holes", "open github", "search black holes"):
                await brain.server.converse(text, device_id=CONVERSE_DEVICE, conversation_id=None)
        finally:
            await brain.stop()

    run(scenario())  # warm-up: the executor's threads are created once
    before = len(threading.enumerate())
    run(scenario())
    assert len(threading.enumerate()) <= before


# -- the owner's success criterion: two devices in one room, one answer -------
#
# 2026-12-17, with the laptop and the Voice PE side by side: "when two
# microphones pick up the same keyword in the same room … he either can
# ignore one of them, or …". Chosen: ignore one. Home Assistant hands JARVIS
# the Voice PE's text, never its audio, so there are no two recordings to
# combine. Whichever device's copy reaches the brain first is the turn; the
# other is dropped without a word.


def test_voice_pe_first_then_the_laptop_one_answer(tmp_path):
    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Hey Jarvis, search black holes"),
        ).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=5)
                assert out["speech"] == "done:search"
                await room.say(woke=True)        # the laptop's copy, later
                await room.expect("heard")
                quiet = await room.quiet(1.0)
                assert [m for m in quiet if m["type"] in ("speech", "text")] == [], \
                    "the laptop says nothing: not even 'One moment'"
                assert [c[0] for c in brain.registry.calls] == ["search"]
        finally:
            await brain.stop()

    run(scenario())


def test_the_laptop_holding_the_floor_and_a_late_voice_pe_copy_one_answer(tmp_path):
    """The laptop already held the floor (it spoke last), so nothing changes
    hands; the Voice PE's copy comes seconds later. The words decide."""
    async def scenario():
        brain = await Brain(
            config(tmp_path),
            transcriber=FakeTranscriber("Jarvis, open github", "Hey Jarvis, turn off the lights"),
            nlu=FakeNLUWith({"turn off the lights": ("lights", 0.9),
                             "turn off the light": ("lights", 0.9),
                             "open github": ("open_app", 0.9)}),
        ).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say()
                await speech_of(room)
                await speech_of(room)  # "Standing by", played as a real edge does
                await until_idle(brain)
                await room.say(woke=True)
                await speech_of(room)
                await asyncio.sleep(2.5)  # later than ECHO_S, within SAME_REQUEST_S
                out = await brain.server.converse("turn off the light", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=5)
                assert out["speech"] == ""
                assert [c[0] for c in brain.registry.calls] == ["open_app", "lights"]
        finally:
            await brain.stop()

    run(scenario())


def test_same_request_allows_a_word_of_difference_but_not_another_request():
    from jarvis.remote.server import same_request

    assert same_request("turn off the lights", "turn off the lights")
    assert same_request("turn off the lights", "turn off the light")
    assert same_request("turn off the lights in the living room", "turn off the light in the living room")
    assert not same_request("turn off the lights", "turn on the lights")
    assert not same_request("what time is it", "what is the weather")
    assert not same_request("", "")
    assert not same_request("yes", "yes please")


class FakeNLUWith:
    def __init__(self, mapping):
        from tests.remote_harness import FakeNLU

        self._nlu = FakeNLU(mapping)

    def predict(self, text):
        return self._nlu.predict(text)

    def explain(self, text):
        return self._nlu.explain(text)


async def until_idle(brain, timeout=8.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        await asyncio.sleep(0.05)
        if brain.link.floor_free:
            return
    raise AssertionError("the conversation never ended")


# -- one "Hey Jarvis", two devices, two transcripts (2026-12-18) ----------------------------------
# Live, the laptop and the Voice PE side by side: when the two transcripts
# differed ("Cancel Edith." / "Can I sell Edith? Progress."), the Voice PE's
# copy waited out the laptop's whole conversation and was answered 21 s
# later; once it waited 25 s and said "One moment". Both woke on the same
# words, so the words cannot be what decides: a copy that comes within
# ONE_WAKE_S of another device hearing a request is that request.

def test_a_voice_pe_copy_in_other_words_is_dropped_not_kept_waiting(tmp_path):
    async def scenario():
        brain = await Brain(
            config(tmp_path, follow_up_s=1.5),
            transcriber=FakeTranscriber("Hey Jarvis, search black holes"),
        ).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await room.expect("heard")
                await asyncio.sleep(1.0)
                out = await brain.server.converse("Can I sell black? Progress.", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=5)
                assert out["speech"] == "", "silent, at once"
                await speech_of(room)
                await speech_of(room, timeout=10)  # "Standing by"
                await until_idle(brain)
                await asyncio.sleep(0.5)
                assert [c[0] for c in brain.registry.calls] == ["search"], "and never run later"
        finally:
            await brain.stop()

    run(scenario())


def test_the_bare_name_on_the_laptop_and_its_own_reply_on_the_voice_pe(tmp_path):
    """"Hey Jarvis." alone on the laptop ("I am already awake, sir."), and the
    Voice PE's recording ran on into that reply."""
    async def scenario():
        brain = await Brain(config(tmp_path, follow_up_s=1.5), transcriber=FakeTranscriber("Hey Jarvis.")).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await room.expect("heard")
                await asyncio.sleep(1.5)
                out = await brain.server.converse("What is E? I am already awake sir.",
                                                  device_id=CONVERSE_DEVICE, conversation_id=None, timeout_s=5)
                assert out["speech"] == ""
        finally:
            await brain.stop()

    run(scenario())


def test_the_laptop_s_late_copy_in_other_words_is_dropped(tmp_path):
    async def scenario():
        brain = await Brain(
            config(tmp_path), transcriber=FakeTranscriber("Hey Jarvis, look up black holes"),
        ).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                out = await brain.server.converse("search black holes", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=5)
                assert out["speech"] == "done:search"
                await room.say(woke=True)
                await room.expect("heard")
                quiet = await room.quiet(2.0)
                assert [m for m in quiet if m["type"] in ("speech", "text")] == []
                assert [c[0] for c in brain.registry.calls] == ["search"]
        finally:
            await brain.stop()

    run(scenario())


def test_after_the_window_the_voice_pe_is_a_room_of_its_own(tmp_path, monkeypatch):
    """Past ONE_WAKE_S it is a new request, and waits its turn as before."""
    monkeypatch.setattr(server_mod, "ONE_WAKE_S", 0.3)

    async def scenario():
        brain = await Brain(config(tmp_path, follow_up_s=1.0),
                            transcriber=FakeTranscriber("Hey Jarvis, search black holes")).start()
        try:
            async with device(brain, ROOM, ROOM_TOKEN) as room:
                await room.say(woke=True)
                await speech_of(room)
                standby_line = asyncio.ensure_future(speech_of(room, timeout=15))
                await asyncio.sleep(0.5)
                out = await brain.server.converse("open github", device_id=CONVERSE_DEVICE,
                                                  conversation_id=None, timeout_s=10)
                assert out["speech"] == "done:open_app"
                await standby_line
        finally:
            await brain.stop()

    run(scenario())

