"""The hooks listener: Alertmanager in, the announcement WAV out.

A port of its own (``[attention] hooks_port``, 8766), because the brain's
8765 speaks only the WebSocket handshake and Alertmanager can only POST.
Plain asyncio, no thread: a request is a few hundred bytes of JSON or one
small file.

- ``POST /alerts``: an Alertmanager webhook body, with ``Authorization:
  Bearer <JARVIS_HOOK_TOKEN>``. No token configured means every request is
  refused.
- ``GET /announce/<name>.wav``: a rendered announcement, by its unguessable
  name (``Announcer``). No token: Music Assistant cannot send one, and the
  name is the secret. Anything that is not such a name is a 404.
- ``POST /converse`` (M10): one text turn from Home Assistant's conversation
  agent (the Voice PE), with ``Authorization: Bearer <JARVIS_CONVERSE_TOKEN>``
  — its own secret, not Alertmanager's. ``{"text", "conversation_id"?,
  "device_id"?}`` -> ``{"speech", "continue_conversation", "conversation_id"}``.
  The request has to *arrive* within the header timeout; the answer may take
  as long as the turn does (``RemoteServer.converse`` bounds that).
- ``GET /healthz``: for jarvis-lb's check.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

MAX_BODY = 1024 * 1024
_HEADER_TIMEOUT_S = 10
_NAME = re.compile(r"[A-Za-z0-9_-]{24,64}\.wav")
#: a /converse caller's device id: what its memory and interaction log are kept under
_DEVICE = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
#: what /converse is for unless the caller says otherwise
DEFAULT_CONVERSE_DEVICE = "voice-pe"
_REASONS = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
            405: "Method Not Allowed", 413: "Payload Too Large"}


class Hooks:
    def __init__(self, *, token: str | None, on_alerts, audio_dir: Path,
                 host: str = "0.0.0.0", port: int = 8766,
                 converse=None, converse_token: str | None = None) -> None:
        self.token = token or ""
        #: M10: ``async (text, *, device_id, conversation_id) -> dict``, or None
        #: when this brain takes no text turns
        self.converse = converse
        self.converse_token = converse_token or ""
        #: called with the parsed body of every accepted ``POST /alerts``
        self.on_alerts = on_alerts
        self.audio_dir = Path(audio_dir)
        self.host = host
        self._port = port
        self._server: asyncio.base_events.Server | None = None

    @property
    def port(self) -> int:
        if self._server is not None and self._server.sockets:
            return self._server.sockets[0].getsockname()[1]
        return self._port

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, self.host, self._port)
        log.info("attention hooks listening on %s:%d", self.host, self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            # Only the request has to arrive in time; a /converse answer is a
            # whole JARVIS turn and is bounded by the turn's own limit.
            request = await asyncio.wait_for(self._read(reader), _HEADER_TIMEOUT_S)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError, ValueError):
            request = None
        if request is None:
            status, body, ctype = 400, b"bad request\n", "text/plain"
        else:
            status, body, ctype = await self._dispatch(*request)
        try:
            head = (f"HTTP/1.1 {status} {_REASONS.get(status, 'Error')}\r\n"
                    f"Content-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                    "Cache-Control: no-store\r\nConnection: close\r\n\r\n")
            writer.write(head.encode() + body)
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass

    async def _read(self, reader: asyncio.StreamReader):
        """The request line, the headers and (for a POST) the body:
        ``(method, path, headers, body)``, or ``(413, ...)`` for a body too
        large to read."""
        line = (await reader.readline()).decode("latin-1").strip()
        parts = line.split()
        if len(parts) != 3:
            raise ValueError("not a request line")
        method, target, _version = parts
        headers: dict[str, str] = {}
        while True:
            raw = await reader.readline()
            if raw in (b"\r\n", b"\n", b""):
                break
            name, _, value = raw.decode("latin-1").partition(":")
            headers[name.strip().lower()] = value.strip()
            if len(headers) > 100:
                raise ValueError("too many headers")
        path = target.split("?", 1)[0]
        body = b""
        if method == "POST":
            length = int(headers.get("content-length") or 0)
            if length > MAX_BODY:
                return method, path, headers, None
            body = await reader.readexactly(length) if length > 0 else b""
        return method, path, headers, body

    @staticmethod
    def _bearer(headers: dict, secret: str) -> bool:
        scheme, _, token = headers.get("authorization", "").partition(" ")
        return bool(secret) and scheme.lower() == "bearer" and hmac.compare_digest(
            token.strip().encode(), secret.encode()
        )

    async def _dispatch(self, method: str, path: str, headers: dict, body: bytes | None):
        if path == "/healthz":
            return 200, b"ok\n", "text/plain"
        if path.startswith("/announce/"):
            if method not in ("GET", "HEAD"):
                return 405, b"", "text/plain"
            return await self._audio(path[len("/announce/"):])
        if path == "/alerts":
            if method != "POST":
                return 405, b"", "text/plain"
            if body is None:
                return 413, b"too large\n", "text/plain"
            if not self._bearer(headers, self.token):
                log.warning("attention hooks: refused an /alerts request without the right token")
                return 401, b"unauthorized\n", "text/plain"
            try:
                payload = json.loads(body or b"{}")
            except ValueError:
                return 400, b"not json\n", "text/plain"
            if not isinstance(payload, dict):
                return 400, b"not an object\n", "text/plain"
            await asyncio.to_thread(self.on_alerts, payload)
            return 200, b"ok\n", "text/plain"
        if path == "/converse":
            if method != "POST":
                return 405, b"", "text/plain"
            if body is None:
                return 413, b"too large\n", "text/plain"
            return await self._converse(headers, body)
        return 404, b"not found\n", "text/plain"

    async def _converse(self, headers: dict, body: bytes):
        if self.converse is None or not self._bearer(headers, self.converse_token):
            log.warning("hooks: refused a /converse request without the right token")
            return 401, b"unauthorized\n", "text/plain"
        try:
            payload = json.loads(body or b"{}")
        except ValueError:
            return 400, b"not json\n", "text/plain"
        if not isinstance(payload, dict):
            return 400, b"not an object\n", "text/plain"
        text = payload.get("text")
        device_id = payload.get("device_id") or DEFAULT_CONVERSE_DEVICE
        conversation_id = payload.get("conversation_id")
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            return 400, b"no text\n", "text/plain"
        if not isinstance(device_id, str) or not _DEVICE.fullmatch(device_id):
            return 400, b"bad device_id\n", "text/plain"
        if conversation_id is not None and not isinstance(conversation_id, str):
            return 400, b"bad conversation_id\n", "text/plain"
        try:
            answer = await self.converse(text.strip(), device_id=device_id,
                                         conversation_id=conversation_id)
        except ValueError as exc:
            return 400, f"{exc}\n".encode(), "text/plain"
        return 200, json.dumps(answer).encode(), "application/json"

    async def _audio(self, name: str):
        if not _NAME.fullmatch(name):
            return 404, b"not found\n", "text/plain"
        path = self.audio_dir / name
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except OSError:
            return 404, b"not found\n", "text/plain"
        return 200, data, "audio/wav"
