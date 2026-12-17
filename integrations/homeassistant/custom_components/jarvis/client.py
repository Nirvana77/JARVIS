"""The JARVIS brain's POST /converse, as the integration speaks to it.

Imports nothing from Home Assistant or aiohttp, so JARVIS's own test suite
can check this half of the contract against the real hooks listener
(tests/test_ha_integration.py). conversation.py does the HTTP.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

PATH = "/converse"
#: spoken when the brain cannot be reached or answers nonsense: Home Assistant
#: says whatever comes back, and silence would look like it never heard
UNREACHABLE = "I can't reach JARVIS right now."


class AuthError(Exception):
    """The brain refused the token."""


@dataclass(frozen=True)
class Request:
    path: str
    headers: dict
    body: bytes


@dataclass(frozen=True)
class Answer:
    speech: str
    continue_conversation: bool


def converse_request(text: str, *, token: str, conversation_id: str | None,
                     device_id: str) -> Request:
    body = {"text": text, "device_id": device_id}
    if conversation_id:
        body["conversation_id"] = conversation_id
    return Request(PATH, _headers(token), json.dumps(body).encode())


def check_request(token: str) -> Request:
    """No text: an authorised brain answers 400 without running a turn."""
    return Request(PATH, _headers(token), b'{"text": ""}')


def token_ok(status: int, _body: bytes = b"") -> bool:
    return status == 400


def parse_answer(status: int, body: bytes) -> Answer:
    if status == 401:
        raise AuthError("the brain refused the token")
    if status != 200:
        return Answer(UNREACHABLE, False)
    try:
        data = json.loads(body)
        speech = data.get("speech", "")
        if not isinstance(speech, str):
            raise ValueError
    except (ValueError, AttributeError):
        return Answer(UNREACHABLE, False)
    return Answer(speech.strip(), bool(data.get("continue_conversation")))


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
