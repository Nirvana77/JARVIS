"""M10 part C: Home Assistant's ``jarvis`` conversation agent, its client half.

The integration (``integrations/homeassistant/custom_components/jarvis/``)
runs inside Home Assistant on the rp4, so its Home Assistant glue is checked
live there (PRD/milestone-10-hey-jarvis-voice-pe.md, Status). What can be
checked here is the contract it shares with the brain: ``client.py`` imports
nothing from Home Assistant, and these tests drive it against the real hooks
listener.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from jarvis.attention.hooks import Hooks

ROOT = Path(__file__).resolve().parent.parent / "integrations/homeassistant/custom_components/jarvis"
TOKEN = "c-s3cret"


def _client():
    spec = importlib.util.spec_from_file_location("jarvis_ha_client", ROOT / "client.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


client = _client()


def _send(base, request):
    """What the integration does with aiohttp, done with urllib."""
    req = urllib.request.Request(base + request.path, data=request.body, method="POST",
                                 headers=request.headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _with_brain(fn, converse):
    async def main():
        hooks = Hooks(token="alerts", on_alerts=lambda body: None, audio_dir=Path("/nonexistent"),
                      host="127.0.0.1", port=0, converse=converse, converse_token=TOKEN)
        await hooks.start()
        try:
            return await asyncio.to_thread(fn, f"http://127.0.0.1:{hooks.port}")
        finally:
            await hooks.stop()

    return asyncio.run(main())


async def _echo(text, *, device_id, conversation_id):
    return {"speech": f"{device_id} heard {text}", "conversation_id": conversation_id,
            "continue_conversation": text.endswith("?")}


def test_the_client_imports_nothing_from_home_assistant():
    import ast

    tree = ast.parse((ROOT / "client.py").read_text())
    imported = {alias.name.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, ast.Import) for alias in node.names}
    imported |= {(node.module or "").split(".")[0] for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom)}
    assert not imported & {"homeassistant", "aiohttp"}


def test_a_turn_round_trips():
    def go(base):
        status, body = _send(base, client.converse_request(
            "what time is it", token=TOKEN, conversation_id="01J", device_id="voice-pe"))
        return client.parse_answer(status, body)

    answer = _with_brain(go, _echo)
    assert answer == client.Answer("voice-pe heard what time is it", False)


def test_a_question_keeps_the_conversation_open():
    def go(base):
        status, body = _send(base, client.converse_request("really?", token=TOKEN,
                                                           conversation_id=None, device_id="voice-pe"))
        return client.parse_answer(status, body)

    assert _with_brain(go, _echo).continue_conversation is True


def test_a_wrong_token_is_an_auth_error():
    def go(base):
        status, body = _send(base, client.converse_request("hi", token="wrong",
                                                           conversation_id=None, device_id="voice-pe"))
        return client.parse_answer(status, body)

    with pytest.raises(client.AuthError):
        _with_brain(go, _echo)


def test_the_token_check_runs_no_turn():
    """The config flow checks the token with an empty request: the brain
    answers 400 (authorised, nothing to say) without running a turn."""
    calls = []

    async def counting(text, *, device_id, conversation_id):
        calls.append(text)
        return await _echo(text, device_id=device_id, conversation_id=conversation_id)

    def go(base):
        good = client.token_ok(*_send(base, client.check_request(TOKEN)))
        bad = client.token_ok(*_send(base, client.check_request("wrong")))
        return good, bad

    assert _with_brain(go, counting) == (True, False)
    assert calls == []


def test_a_brain_error_says_so_in_the_answer():
    """Home Assistant speaks whatever comes back: a failure must be a line,
    not silence."""
    assert client.parse_answer(500, b"boom").speech == client.UNREACHABLE
    assert client.parse_answer(200, b"not json").speech == client.UNREACHABLE


def test_an_empty_answer_is_silence_not_an_error():
    """The laptop heard the same request and answers it (M10's one answer
    from two devices): the Voice PE says nothing."""
    body = json.dumps({"speech": "", "continue_conversation": False}).encode()
    assert client.parse_answer(200, body) == client.Answer("", False)


def test_the_manifest_is_a_conversation_integration():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert manifest["domain"] == "jarvis"
    assert manifest["config_flow"] is True
    assert "conversation" in manifest["dependencies"]
    assert manifest["requirements"] == []
    assert manifest["version"]
