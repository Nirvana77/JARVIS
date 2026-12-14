"""The attention loop's state, in ``data/attention/state.json``.

``data/`` is shared by the dev brain and the pod (CLAUDE.md), and both may
receive an alert (jarvis-lb sends Alertmanager to whichever is up). So the
state lives in one file, read-modify-written under the learning stores'
``flock`` (``jarvis.learning._files``):

- ``lease``: which brain speaks. One at a time; the dev brain (priority 1)
  takes it over from the pod (0), and a holder that stops renewing loses it.
- ``inbox``: alerts received by either brain, for the holder to decide on.
- ``announced``: keys already said, so nothing is said twice, by either
  brain, across restarts.
- ``pending`` (held for a break), ``away`` (for the welcome back),
  ``firing`` (alerts not yet resolved), ``digest`` (what "any news?" reads),
  ``interrupts``, ``quiet_until``, ``news_cursor``.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

from jarvis.learning._files import locked, read_json, write_json

#: announced keys and digest entries are forgotten after this long
KEEP_S = 14 * 24 * 3600.0
DIGEST_KEEP_S = 48 * 3600.0
MAX_LIST = 500


def _empty() -> dict:
    return {
        "lease": {}, "inbox": [], "announced": {}, "pending": [], "away": [], "firing": {},
        "digest": [], "interrupts": [], "quiet_until": 0.0, "news_cursor": None,
        # M11 part D: what was said last ("explain it"), and topics silenced
        "last_said": None, "muted": {},
    }


class AttentionStore:
    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.path = self.dir / "state.json"

    @contextlib.contextmanager
    def update(self):
        """The state, locked; written back atomically when the block ends
        without an exception."""
        with locked(self.path):
            state = _empty()
            loaded = read_json(self.path, None)
            if isinstance(loaded, dict):
                state.update(loaded)
            yield state
            for name in ("inbox", "pending", "away", "digest", "interrupts"):
                state[name] = state[name][-MAX_LIST:]
            write_json(self.path, state)

    def read(self) -> dict:
        with self.update() as state:
            return state

    # -- the lease ----------------------------------------------------------

    def take_lease(self, holder: str, priority: int, *, now: float, ttl: float) -> bool:
        with self.update() as state:
            lease = state["lease"] or {}
            mine = lease.get("holder") == holder
            expired = float(lease.get("expires", 0)) <= now
            outranks = priority > int(lease.get("priority", -1))
            if mine or expired or outranks:
                state["lease"] = {"holder": holder, "priority": priority, "expires": now + ttl}
                return True
            return False

    def release_lease(self, holder: str) -> None:
        with self.update() as state:
            if (state["lease"] or {}).get("holder") == holder:
                state["lease"] = {}

    # -- the inbox (either brain writes, the holder reads) -------------------

    def add_inbox(self, items: list[dict]) -> None:
        if not items:
            return
        with self.update() as state:
            state["inbox"].extend(items)

    @staticmethod
    def prune(state: dict, now: float) -> None:
        state["announced"] = {k: t for k, t in state["announced"].items() if now - float(t) < KEEP_S}
        state["digest"] = [d for d in state["digest"] if now - float(d.get("created", 0)) < DIGEST_KEEP_S]
        state["interrupts"] = [t for t in state["interrupts"] if now - float(t) < 3600.0]
        state["muted"] = {k: t for k, t in (state.get("muted") or {}).items() if float(t) > now}
