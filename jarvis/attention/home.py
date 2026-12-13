"""Home Assistant: is the owner home, is it a good moment, and the speaker.

Reached through Twingate (a resource for 192.168.1.169 TCP 8123, granted to
kevin-ai's service account; PRD part E). The long-lived token is ``HA_TOKEN``
in ``.env``. It never appears in a log line: errors are logged by type and
entity, never by request.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_TIMEOUT_S = 8


class HomeAssistant:
    def __init__(self, url: str, token: str, *, session=None, timeout_s: float = _TIMEOUT_S) -> None:
        self.url = url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self._session = session
        self.timeout_s = timeout_s
        #: the last call worked; the first failure after a success is logged
        self.available = True

    def _http(self):
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    def _failed(self, what: str, exc: BaseException) -> None:
        if self.available:
            log.warning("Home Assistant: %s failed (%s)", what, type(exc).__name__)
        self.available = False

    def state(self, entity_id: str) -> str | None:
        """The entity's state, or None when it cannot be read."""
        try:
            r = self._http().get(f"{self.url}/api/states/{entity_id}", headers=self._headers,
                                 timeout=self.timeout_s)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            value = r.json().get("state")
        except Exception as exc:  # noqa: BLE001
            self._failed(f"reading {entity_id}", exc)
            return None
        self.available = True
        return None if value is None else str(value)

    def call(self, domain: str, service: str, data: dict, timeout_s: float | None = None) -> None:
        """Call a service. Raises on failure: the caller falls back.
        ``timeout_s``: for a service that answers only once it is done."""
        try:
            r = self._http().post(f"{self.url}/api/services/{domain}/{service}", headers=self._headers,
                                  json=data, timeout=timeout_s or self.timeout_s)
            r.raise_for_status()
        except Exception as exc:
            self._failed(f"{domain}.{service}", exc)
            raise
        self.available = True


class Presence:
    """Home = the phone is on the home WiFi (the SSID starts with the prefix).
    Not GPS: the owner asked for the WiFi, and GPS is too loose to decide when
    to speak. Away only after ``grace_s`` off it: a phone in deep sleep drops
    the WiFi for a moment now and then."""

    def __init__(self, ssid_prefix: str, grace_s: float) -> None:
        self.prefix = ssid_prefix
        self.grace_s = grace_s
        self.state = "unknown"
        self._off_since: float | None = None

    def update(self, ssid: str | None, now: float) -> str:
        if ssid is None:
            return self.state           # Home Assistant did not answer: no change
        if self.prefix and ssid.startswith(self.prefix):
            self.state = "home"
            self._off_since = None
            return self.state
        if self.state == "unknown":
            self.state = "away"
            return self.state
        if self._off_since is None:
            self._off_since = now
        if self.state == "home" and now - self._off_since > self.grace_s:
            self.state = "away"
        return self.state
