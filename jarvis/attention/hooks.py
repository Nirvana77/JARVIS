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
_REASONS = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
            405: "Method Not Allowed", 413: "Payload Too Large"}


class Hooks:
    def __init__(self, *, token: str | None, on_alerts, audio_dir: Path,
                 host: str = "0.0.0.0", port: int = 8766) -> None:
        self.token = token or ""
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
            status, body, ctype = await asyncio.wait_for(self._request(reader), _HEADER_TIMEOUT_S)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError, ValueError):
            status, body, ctype = 400, b"bad request\n", "text/plain"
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

    async def _request(self, reader: asyncio.StreamReader):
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

        if path == "/healthz":
            return 200, b"ok\n", "text/plain"
        if path.startswith("/announce/"):
            if method not in ("GET", "HEAD"):
                return 405, b"", "text/plain"
            return await self._audio(path[len("/announce/"):])
        if path == "/alerts":
            if method != "POST":
                return 405, b"", "text/plain"
            length = int(headers.get("content-length") or 0)
            if length > MAX_BODY:
                return 413, b"too large\n", "text/plain"
            body = await reader.readexactly(length) if length > 0 else b""
            scheme, _, token = headers.get("authorization", "").partition(" ")
            if not self.token or scheme.lower() != "bearer" or not hmac.compare_digest(
                token.strip().encode(), self.token.encode()
            ):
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
        return 404, b"not found\n", "text/plain"

    async def _audio(self, name: str):
        if not _NAME.fullmatch(name):
            return 404, b"not found\n", "text/plain"
        path = self.audio_dir / name
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except OSError:
            return 404, b"not found\n", "text/plain"
        return 200, data, "audio/wav"
