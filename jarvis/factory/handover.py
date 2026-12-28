"""M12: the brain's side of the Claude bridge (``services/claude-bridge``).

What the skill factory declines (``CANNOT``) is handed to a Claude Code
session the bridge starts; this is the client the orchestrator calls, from
worker threads, and the little state it keeps so that a brain that restarts
does not repeat what it already passed on. See
PRD/milestone-12-claude-code-learns.md.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import httpx

#: one long poll waits at most this long for an event
POLL_WAIT_S = 25.0


class HandoverUnavailable(Exception):
    """The bridge is off, down, refused, or has no room today."""


class BridgeClient:
    def __init__(self, url: str, token: str, *, name: str = "Claude Code", timeout_s: float = 10.0) -> None:
        self.url = url.rstrip("/")
        #: what JARVIS calls the session (``[claude_code] name``)
        self.name = name
        self._headers = {"Authorization": f"Bearer {token}"}
        self.timeout_s = timeout_s

    def _call(self, method: str, path: str, *, body=None, params=None, timeout=None) -> dict:
        try:
            r = httpx.request(
                method, f"{self.url}{path}", json=body, params=params, headers=self._headers,
                timeout=timeout or self.timeout_s,
            )
        except httpx.HTTPError as exc:
            raise HandoverUnavailable(f"the bridge is not reachable: {exc}") from exc
        if r.status_code >= 400:
            try:
                why = r.json().get("error", "")
            except ValueError:
                why = r.text[:200]
            raise HandoverUnavailable(f"the bridge said {r.status_code}: {why}")
        return r.json()

    def start(self, request: dict) -> dict:
        return self._call("POST", "/jobs", body=request, timeout=self.timeout_s + 600)

    def open_jobs(self) -> list[dict]:
        return list(self._call("GET", "/jobs").get("jobs", []))

    def events(self, job_id: str, after: int = 0, wait: float = POLL_WAIT_S) -> list[dict]:
        return list(self._call(
            "GET", f"/jobs/{job_id}/events", params={"after": after, "wait": wait},
            timeout=wait + self.timeout_s,
        ).get("events", []))

    def progress(self) -> dict | None:
        """The running job (or the last one today), with what it last said and
        what is on its branch; None when nothing was handed over."""
        return self._call("GET", "/progress").get("job")

    def answer(self, job_id: str, qid: str, text: str) -> None:
        self._call("POST", f"/jobs/{job_id}/answer", body={"qid": qid, "text": text})

    def message(self, job_id: str, text: str, question: bool = False) -> dict:
        """The owner, to the running session: ``{"answered": bool}`` (it was
        the answer to a question the session was waiting on)."""
        return self._call("POST", f"/jobs/{job_id}/message", body={"text": text, "question": question})

    def cancel(self, job_id: str) -> bool:
        """Stop the session ("cancel Edith"); False if it had already ended."""
        return bool(self._call("POST", f"/jobs/{job_id}/cancel", body={}).get("cancelled"))


def build_bridge(config) -> BridgeClient | None:
    """The client, when ``[claude_code]`` is on and has a URL and a token."""
    cc = config.claude_code
    if not (cc.enabled and cc.url and config.bridge_token):
        return None
    return BridgeClient(cc.url, config.bridge_token, name=cc.name)


def build_progress_reader(config) -> BridgeClient | None:
    """A client only for "what is Edith doing?": the bridge's url and token,
    whether or not ``[claude_code] enabled``. The brain that leaves it off
    (both would follow the same session) can still ask how a session is
    getting on; it never starts or follows one with this."""
    cc = config.claude_code
    if not (cc.url and config.bridge_token):
        return None
    return BridgeClient(cc.url, config.bridge_token, name=cc.name)


class HandoverState:
    """``data/learning/handover.json``: per open job, the last event passed
    on and the device it was asked from. Written atomically; ``data/`` is
    shared between brains, and only the one following a job writes it."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def jobs(self) -> dict[str, dict]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, self.path)

    def set(self, job_id: str, *, after: int, device: str | None) -> None:
        with self._lock:
            data = self.jobs()
            data[job_id] = {"after": after, "device": device}
            self._write(data)

    def drop(self, job_id: str) -> None:
        with self._lock:
            data = self.jobs()
            if data.pop(job_id, None) is not None:
                self._write(data)
