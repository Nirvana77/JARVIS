"""Where the things worth saying come from: the alarm-stack (an Alertmanager
webhook) and cybernews (``GET /api/stories`` on its LAN address)."""

from __future__ import annotations

import logging

from jarvis.attention.lines import and_list, lower_first, sentence
from jarvis.attention.policy import Item, level_of_alert, level_of_story

log = logging.getLogger(__name__)

_TIMEOUT_S = 10


# -- Alertmanager ---------------------------------------------------------------


def _humanise(alertname: str) -> str:
    """"NodeNotReady" -> "node not ready", when an alert has no summary."""
    out = []
    for i, ch in enumerate(alertname):
        if ch.isupper() and i and not alertname[i - 1].isupper():
            out.append(" ")
        out.append(ch)
    return "".join(out).lower()


def _alert_line(level: str, summary: str) -> str:
    if level == "bike":
        return f"Sir, the motorcycle alarm: {lower_first(summary)}."
    if level == "now":
        return f"Sir, an urgent alert: {lower_first(summary)}."
    return sentence(f"Sir, an alert: {lower_first(summary)}")


def items_from_alertmanager(payload: dict, *, now: float) -> list[Item]:
    """One item per alert in a webhook body (version 4). A malformed alert is
    skipped, never fatal: the webhook is the one thing that must not stop."""
    items: list[Item] = []
    alerts = payload.get("alerts") if isinstance(payload, dict) else None
    for a in alerts if isinstance(alerts, list) else []:
        if not isinstance(a, dict) or not isinstance(a.get("labels"), dict):
            continue
        labels = a["labels"]
        annotations = a.get("annotations") if isinstance(a.get("annotations"), dict) else {}
        fingerprint = str(a.get("fingerprint") or "")
        starts = str(a.get("startsAt") or "")
        if not fingerprint:
            continue
        summary = str(annotations.get("summary") or _humanise(str(labels.get("alertname", "an alert"))))
        firing_key = f"alert:{fingerprint}:{starts}"
        level = level_of_alert(labels)
        if a.get("status") == "resolved":
            items.append(Item(
                key=f"resolved:{fingerprint}:{starts}", kind="resolved", level="break",
                line=f"That has cleared, sir: {lower_first(summary)}.", title=summary,
                created=now, ref=firing_key,
            ))
        else:
            items.append(Item(
                key=firing_key, kind="alert", level=level, line=_alert_line(level, summary),
                title=summary, created=now, ref=fingerprint,
            ))
    return items


# -- cybernews ------------------------------------------------------------------


def item_from_story(story: dict, *, now: float) -> Item:
    severity = str(story.get("severity") or "medium").lower()
    headline = str(story.get("headline") or story.get("title") or "a security story")
    servers = tuple(sorted(story.get("server_hits") or {}))
    level = level_of_story(story)
    if servers:
        line = f"Sir, a {severity} security story affects {and_list(servers)}: {lower_first(headline)}."
    elif story.get("important"):
        line = f"Sir, a {severity} security story about {story['important']}: {lower_first(headline)}."
    else:
        line = f"Sir, a {severity} security story: {lower_first(headline)}."
    return Item(
        key=f"news:{story.get('id')}:{severity}", kind="news", level=level, line=line,
        title=headline, created=now, ref=str(story.get("id")),
        read=bool(story.get("read_at")), servers=servers,
    )


class CybernewsFeed:
    """``GET /api/stories?since=`` on cybernews's LAN address."""

    def __init__(self, url: str, *, session=None) -> None:
        self.url = url.rstrip("/")
        self._session = session

    def fetch(self, since: float) -> list[dict] | None:
        """The stories created after ``since``, or None when cybernews could
        not be asked (logged once per failure, not raised)."""
        import requests

        http = self._session or requests
        try:
            response = http.get(f"{self.url}/api/stories", params={"since": since, "limit": 200},
                                timeout=_TIMEOUT_S)
            response.raise_for_status()
            stories = response.json().get("stories")
        except Exception as exc:  # noqa: BLE001
            log.warning("cybernews: %s", exc)
            return None
        return [s for s in stories if isinstance(s, dict)] if isinstance(stories, list) else []
