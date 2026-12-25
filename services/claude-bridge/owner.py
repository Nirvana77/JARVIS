#!/usr/bin/env python3
"""The owner, through JARVIS — the command a Claude Code session started by
the bridge (M12) uses to talk to them. Stdlib only.

    owner.py ask "Which calendar do you use, sir?"   # prints their spoken answer
    owner.py tell "The tests are written."
    owner.py reply "Through Home Assistant's switch, sir."   # to the owner's question
    owner.py done "I can read your calendar now. Ask me what's next on it."
    owner.py done --failed "It needs a password I could not get."
    owner.py hook        # the session's Stop hook: what it said, on stdin

The job, the bridge and this session's key come from the environment the
bridge started the session with: JARVIS_BRIDGE_URL, JARVIS_BRIDGE_JOB,
JARVIS_BRIDGE_KEY. Outside such a session the hook does nothing.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ASK_TIMEOUT_S = 3600.0


def parse(argv: list[str]) -> tuple[str, str, bool]:
    if not argv or argv[0] not in ("ask", "tell", "reply", "done", "hook"):
        raise SystemExit("usage: owner.py ask|tell|reply|done [--failed] TEXT  |  owner.py hook")
    cmd, rest = argv[0], argv[1:]
    ok = True
    if cmd == "done" and rest[:1] == ["--failed"]:
        ok, rest = False, rest[1:]
    return cmd, " ".join(rest).strip(), ok


def call(env: dict, cmd: str, text: str, ok: bool = True) -> str:
    """One call to the bridge; the answer for ``ask``, else ``""``."""
    try:
        url, job, key = env["JARVIS_BRIDGE_URL"], env["JARVIS_BRIDGE_JOB"], env["JARVIS_BRIDGE_KEY"]
    except KeyError:
        raise SystemExit("not in a session the bridge started (no JARVIS_BRIDGE_* in the environment)")
    body: dict = {"text": text}
    if cmd == "done":
        body["ok"] = ok
    if cmd == "ask":
        body["timeout"] = ASK_TIMEOUT_S
    req = urllib.request.Request(
        f"{url.rstrip('/')}/jobs/{job}/{cmd}", data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "X-Bridge-Key": key},
    )
    try:
        with urllib.request.urlopen(req, timeout=ASK_TIMEOUT_S + 60) as r:
            reply = json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"the bridge said {e.code}: {e.read().decode(errors='replace')[:200]}")
    except OSError as e:
        raise SystemExit(f"the bridge is not reachable: {e}")
    return str(reply.get("answer", "")) if cmd == "ask" else ""


def last_message(data: dict) -> str:
    """The text of the session's last message, from the Stop hook's input."""
    if data.get("last_assistant_message"):
        return str(data["last_assistant_message"])
    path = data.get("transcript_path")
    if not path:
        return ""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    for line in reversed(lines):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") != "assistant":
            continue
        content = (e.get("message") or {}).get("content")
        if isinstance(content, list):
            parts = [c.get("text", "") for c in content if c.get("type") == "text"]
            if any(parts):
                return "\n".join(parts)
    return ""


def main(argv: list[str]) -> int:
    cmd, text, ok = parse(argv)
    if cmd == "hook":
        # a hook must never get in the session's way
        try:
            if "JARVIS_BRIDGE_JOB" in os.environ:
                said = last_message(json.load(sys.stdin))
                if said.strip():
                    call(dict(os.environ), "stopped", said)
        except (SystemExit, Exception):  # noqa: BLE001
            pass
        return 0
    if not text:
        raise SystemExit(f"owner.py {cmd}: nothing to say")
    answer = call(dict(os.environ), cmd, text, ok)
    if cmd == "ask":
        print(answer if answer else "(no answer: decide for yourself, or ask again later)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
