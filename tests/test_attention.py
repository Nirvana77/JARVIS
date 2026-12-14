"""M9 stage 1: JARVIS speaks first, when it matters and when the owner is home.

PRD/milestone-9-screen-and-security-news.md, parts C to F: the attention loop's
decision table, the alarm-stack's alerts (Alertmanager webhook), cybernews's
stories, Home Assistant presence (the phone on the home WiFi) and the Nest Mini
as a speaker.

Nothing here reaches Home Assistant, cybernews, the voder or a real brain: every
one of them is a fake, and every file goes under tmp_path.
"""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from jarvis.attention import Attention
from jarvis.attention.home import HomeAssistant, Presence
from jarvis.attention.hooks import Hooks
from jarvis.attention.lines import combine, welcome_back
from jarvis.attention.policy import Item, Situation, decide, level_of_alert, level_of_story
from jarvis.attention.sources import items_from_alertmanager, item_from_story
from jarvis.attention.store import AttentionStore
from jarvis.attention.announce import Announcer

HOUR = 3600.0


# -- fixtures and fakes -----------------------------------------------------


def alert(name, severity, *, source="homelab", status="firing", fp=None, starts="2026-12-13T10:00:00Z",
          summary=None, **labels):
    return {
        "status": status,
        "labels": {"alertname": name, "severity": severity, "source": source, **labels},
        "annotations": {"summary": summary or f"{name} fired"},
        "startsAt": starts,
        "endsAt": "0001-01-01T00:00:00Z" if status == "firing" else "2026-12-13T11:00:00Z",
        "fingerprint": fp or f"fp-{name}",
    }


def webhook(*alerts, status="firing"):
    """An Alertmanager webhook body (version 4), as the ntfy receiver sends it."""
    return {
        "version": "4", "receiver": "ntfy", "status": status, "groupKey": "{}:{}",
        "groupLabels": {}, "commonLabels": {}, "commonAnnotations": {}, "externalURL": "",
        "alerts": list(alerts),
    }


def story(sid, severity="high", *, hits=None, important=None, read_at=None, headline=None,
          created=1000.0):
    return {
        "id": sid, "headline": headline or f"Story {sid}", "title": "", "summary": "",
        "severity": severity, "escalated": None, "product": "", "app_type": "", "cves": [],
        "server_hits": hits or {}, "important": important, "site": "x", "published": None,
        "created": created, "read_at": read_at, "notified": True, "url": f"/a/{sid}",
    }


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


class FakeHA:
    """Home Assistant: entity states to read, service calls recorded (with
    the timeout each was given)."""

    def __init__(self, **states):
        self.states = {
            "sensor.phone_wifi": "Navanda_5G",
            "sensor.phone_dnd": "off",
            "media_player.tv": "idle",
            **states,
        }
        self.calls = []
        self.fail = False

    def state(self, entity):
        if self.fail:
            return None
        return self.states.get(entity)

    def call(self, domain, service, data, timeout_s=None):
        if self.fail:
            raise ConnectionError("HA is down")
        self.calls.append((domain, service, data))
        self.timeouts = getattr(self, "timeouts", []) + [timeout_s]


class FakeSpeaker:
    """Announcer stand-in: what was said, and whether the watch got it too."""

    def __init__(self):
        self.said = []
        #: M11 part D: was it for every room (the bike)?
        self.everywhere = []

    async def say(self, text, *, watch=False, everywhere=False):
        self.said.append((text, watch))
        self.everywhere.append(everywhere)
        return ["nest"] + (["watch"] if watch else [])


class FakeFeed:
    def __init__(self, stories=()):
        self.stories = list(stories)
        self.asked = []

    def fetch(self, since):
        self.asked.append(since)
        return [s for s in self.stories if s["created"] > since]


def make(tmp_path, *, clock=None, ha=None, feed=None, speaker=None, holder="dev", priority=1,
         busy=None, **overrides):
    from jarvis.attention import AttentionSettings

    settings = AttentionSettings(
        presence_entity="sensor.phone_wifi", ssid_prefix="Navanda", away_grace_s=120,
        dnd_entity="sensor.phone_dnd", media_players=("media_player.tv",),
        max_hold_s=30 * 60, max_interrupts_per_hour=2, quiet_start="23:00", quiet_end="07:00",
        timezone="UTC", welcome_delay_s=0, news_interval_s=120, lease_s=30,
    )
    for k, v in overrides.items():
        setattr(settings, k, v)
    clock = clock or Clock(_utc(12))
    return Attention(
        settings,
        store=AttentionStore(tmp_path / "attention"),
        home=ha if ha is not None else FakeHA(),
        feed=feed,
        speaker=speaker if speaker is not None else FakeSpeaker(),
        holder=holder,
        priority=priority,
        clock=clock,
        busy=busy or (lambda: False),
    )


def _utc(hour, minute=0):
    """An epoch time on 2026-12-14 at hour:minute UTC (a Monday)."""
    import datetime as dt

    return dt.datetime(2026, 12, 14, hour, minute, tzinfo=dt.timezone.utc).timestamp()


def run(coro):
    return asyncio.run(coro)


# -- the decision table (policy.decide is code, not the LLM) ----------------


def _item(level, kind="alert"):
    return Item(key=f"k-{level}", kind=kind, level=level, line="x", title="x", created=0.0)


HOME = Situation(home=True)


@pytest.mark.parametrize("level,expected", [
    ("bike", "now"), ("now", "now"), ("break", "hold"), ("digest", "digest"),
])
def test_at_home_and_free_each_level_does_what_the_table_says(level, expected):
    assert decide(_item(level), HOME) == expected


@pytest.mark.parametrize("level", ["bike", "now", "break"])
def test_away_nothing_is_spoken_it_is_kept_for_the_welcome_back(level):
    assert decide(_item(level), Situation(home=False)) == "away"


def test_away_a_digest_item_still_goes_to_the_digest():
    assert decide(_item("digest"), Situation(home=False)) == "digest"


@pytest.mark.parametrize("sit", [
    Situation(home=True, in_session=True),
    Situation(home=True, quiet=True),
    Situation(home=True, dnd=True),
    Situation(home=True, interrupts_last_hour=2, max_interrupts=2),
])
def test_the_bike_interrupts_anything(sit):
    """The owner's choice (2026-12-13): a possible theft interrupts a
    conversation, quiet hours, do-not-disturb and the hourly cap."""
    assert decide(_item("bike"), sit) == "now"


@pytest.mark.parametrize("sit", [
    Situation(home=True, in_session=True),
    Situation(home=True, quiet=True),
    Situation(home=True, dnd=True),
    Situation(home=True, interrupts_last_hour=2, max_interrupts=2),
])
def test_an_urgent_alert_waits_for_a_conversation_quiet_hours_dnd_or_the_cap(sit):
    assert decide(_item("now"), sit) == "hold"


def test_read_in_cybernews_means_never_spoken():
    item = _item("now", kind="news")
    item.read = True
    assert decide(item, HOME) == "drop"


# -- levels from the alarm-stack's labels and cybernews's fields --------------


@pytest.mark.parametrize("labels,level", [
    ({"alertname": "MotorcyclePowerCut", "severity": "critical", "source": "swetrack"}, "bike"),
    ({"alertname": "MotorcycleGeofenceBreach", "severity": "critical", "source": "swetrack"}, "bike"),
    ({"alertname": "MotorcycleLowBattery", "severity": "warning", "source": "swetrack"}, "digest"),
    ({"alertname": "NodeNotReady", "severity": "urgent", "source": "homelab"}, "now"),
    ({"alertname": "ScrapeTargetDown", "severity": "critical", "source": "homelab"}, "now"),
    ({"alertname": "ForgejoDown", "severity": "high", "source": "homelab"}, "break"),
    ({"alertname": "OtaBuildFailed", "severity": "warning"}, "digest"),
    ({"alertname": "Something"}, "digest"),
])
def test_alert_levels(labels, level):
    assert level_of_alert(labels) == level


@pytest.mark.parametrize("s,level", [
    (story(1, "critical", hits={"master": ["k3s"]}), "now"),
    (story(2, "critical", important="Docker"), "now"),
    (story(3, "high", hits={"kevin-ai": ["Docker"]}), "break"),
    (story(4, "critical"), "break"),                       # day to day: a big 0-day elsewhere
    (story(5, "high"), "digest"),
    (story(6, "medium", hits={"master": ["k3s"]}), "digest"),
    (story(7, "low"), "digest"),
])
def test_story_levels(s, level):
    assert level_of_story(s) == level


# -- reading the webhook and the stories ------------------------------------


def test_a_webhook_becomes_one_item_per_alert_keyed_by_fingerprint_and_start():
    items = items_from_alertmanager(webhook(
        alert("NodeNotReady", "urgent", node="worker-2", summary="worker-2 is not ready"),
        alert("ForgejoDown", "high"),
    ), now=5.0)
    assert [i.key for i in items] == [
        "alert:fp-NodeNotReady:2026-12-13T10:00:00Z", "alert:fp-ForgejoDown:2026-12-13T10:00:00Z",
    ]
    assert items[0].level == "now" and "worker-2 is not ready" in items[0].line
    assert items[0].kind == "alert" and items[0].ref == "fp-NodeNotReady"


def test_a_resolved_alert_is_a_resolved_item_for_the_same_firing():
    (item,) = items_from_alertmanager(webhook(alert("ForgejoDown", "high", status="resolved")), now=5.0)
    assert item.kind == "resolved"
    assert item.key == "resolved:fp-ForgejoDown:2026-12-13T10:00:00Z"
    assert item.ref == "alert:fp-ForgejoDown:2026-12-13T10:00:00Z"


def test_the_bike_line_says_it_is_the_motorcycle():
    (item,) = items_from_alertmanager(
        webhook(alert("MotorcyclePowerCut", "critical", source="swetrack", summary="External power cut")),
        now=0.0,
    )
    assert item.level == "bike"
    assert "motorcycle" in item.line.lower() and "External power cut" in item.line


def test_a_story_names_the_servers_it_hits_and_its_key_follows_its_severity():
    item = item_from_story(story(9, "critical", hits={"master": ["k3s"], "worker-1": ["k3s"]},
                                 headline="k3s flaw lets pods escape"), now=0.0)
    assert item.key == "news:9:critical"
    assert "master" in item.line and "worker-1" in item.line and "k3s flaw" in item.line
    assert "critical" in item.line
    worse = item_from_story(story(9, "high"), now=0.0)
    assert worse.key != item.key   # an escalation is a new decision


def test_garbage_in_the_webhook_is_skipped_not_fatal():
    assert items_from_alertmanager({"alerts": [{"labels": "nope"}, None]}, now=0.0) == []
    assert items_from_alertmanager({}, now=0.0) == []


# -- wording ------------------------------------------------------------------


def test_combine_says_up_to_three_and_counts_the_rest():
    items = [Item(key=str(i), kind="alert", level="break", line=f"Line {i}.", title=f"t{i}", created=0)
             for i in range(5)]
    text = combine(items)
    assert "Line 0." in text and "Line 2." in text and "Line 3." not in text
    assert "2 more" in text


def test_welcome_back_says_what_is_still_firing_first():
    firing = Item(key="alert:a:1", kind="alert", level="now", line="", title="the NAS volume is degraded",
                  created=0, ref="a")
    cleared = Item(key="alert:b:1", kind="alert", level="now", line="", title="worker-2 was not ready",
                   created=0, ref="b")
    news = Item(key="news:1:high", kind="news", level="break", line="", title="k3s flaw", created=0,
                servers=("master",))
    text = welcome_back([cleared, firing, news], still_firing={"alert:a:1"})
    assert text.index("still") < text.index("worker-2")
    assert "the NAS volume is degraded" in text and "k3s flaw" in text


def test_nothing_while_away_means_no_welcome_back():
    assert welcome_back([], still_firing=set()) is None


# -- presence: the phone on the home WiFi -----------------------------------


def test_presence_is_the_ssid_prefix_not_gps():
    p = Presence("Navanda", grace_s=120)
    assert p.update("Navanda_5G", now=0) == "home"
    assert p.update("<not connected>", now=10) == "home"      # within the grace
    assert p.update("<not connected>", now=131) == "away"
    assert p.update("SomeCafe", now=200) == "away"
    assert p.update("Navanda_5G", now=300) == "home"


def test_a_short_wifi_drop_changes_nothing():
    p = Presence("Navanda", grace_s=120)
    p.update("Navanda_5G", now=0)
    p.update("<not connected>", now=10)
    assert p.update("Navanda_5G", now=100) == "home"
    assert p.update("<not connected>", now=150) == "home"       # the grace restarts
    assert p.update("<not connected>", now=269) == "home"
    assert p.update("<not connected>", now=271) == "away"


def test_unknown_until_home_assistant_has_answered():
    p = Presence("Navanda", grace_s=120)
    assert p.state == "unknown"
    assert p.update(None, now=0) == "unknown"


# -- the store: shared by the two brains -------------------------------------


def test_only_one_brain_holds_the_lease_and_the_dev_brain_takes_it_over(tmp_path):
    store = AttentionStore(tmp_path)
    assert store.take_lease("pod", 0, now=0, ttl=30)
    assert not store.take_lease("other-pod", 0, now=10, ttl=30)
    assert store.take_lease("dev", 1, now=10, ttl=30)          # higher priority wins
    assert not store.take_lease("pod", 0, now=20, ttl=30)
    assert store.take_lease("pod", 0, now=41, ttl=30)          # dev stopped renewing


def test_a_corrupt_state_file_is_moved_aside_not_fatal(tmp_path):
    store = AttentionStore(tmp_path)
    (tmp_path / "state.json").write_text("{nope")
    assert store.take_lease("dev", 1, now=0, ttl=30)
    assert list(tmp_path.glob("state.json.corrupt-*"))


# -- the loop ------------------------------------------------------------------


def test_an_urgent_alert_at_home_is_said_once_however_often_alertmanager_repeats(tmp_path):
    att = make(tmp_path)
    body = webhook(alert("NodeNotReady", "urgent", summary="worker-2 is not ready"))
    att.receive_alerts(body)
    run(att.tick())
    att.receive_alerts(body)          # the 15-minute repeat
    att.clock.advance(15 * 60)
    run(att.tick())
    said = [t for t, _ in att.speaker.said]
    assert len(said) == 1 and "worker-2 is not ready" in said[0]
    assert att.speaker.said[0][1] is True          # urgent: the watch too


def test_two_brains_on_one_data_dir_announce_once(tmp_path):
    dev = make(tmp_path, holder="dev", priority=1)
    pod = make(tmp_path, holder="pod", priority=0, clock=dev.clock)
    pod.receive_alerts(webhook(alert("NodeNotReady", "urgent")))   # it reached the pod's hook
    run(pod.tick())
    run(dev.tick())
    run(pod.tick())
    assert len(dev.speaker.said) + len(pod.speaker.said) == 1


def test_a_restart_does_not_repeat_what_was_said(tmp_path):
    att = make(tmp_path)
    body = webhook(alert("NodeNotReady", "urgent"))
    att.receive_alerts(body)
    run(att.tick())
    again = make(tmp_path, clock=att.clock)
    again.clock.advance(60)
    again.receive_alerts(body)
    run(again.tick())
    assert again.speaker.said == []


def test_a_high_alert_waits_for_the_end_of_a_conversation(tmp_path):
    att = make(tmp_path)
    att.receive_alerts(webhook(alert("ForgejoDown", "high", summary="Forgejo is down")))
    run(att.tick())
    assert att.speaker.said == []
    att.session_ended()
    run(att.tick())
    assert len(att.speaker.said) == 1 and "Forgejo is down" in att.speaker.said[0][0]
    assert att.speaker.said[0][1] is False         # not urgent: the room, not the wrist


def test_a_held_item_is_said_when_the_tv_stops(tmp_path):
    ha = FakeHA(**{"media_player.tv": "playing"})
    att = make(tmp_path, ha=ha)
    run(att.tick())
    att.receive_alerts(webhook(alert("ForgejoDown", "high")))
    run(att.tick())
    assert att.speaker.said == []
    ha.states["media_player.tv"] = "paused"
    run(att.tick())
    assert len(att.speaker.said) == 1


def test_a_held_item_is_said_when_do_not_disturb_ends(tmp_path):
    ha = FakeHA(**{"sensor.phone_dnd": "priority_only"})
    att = make(tmp_path, ha=ha)
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent")))
    run(att.tick())
    assert att.speaker.said == []
    ha.states["sensor.phone_dnd"] = "off"
    run(att.tick())
    assert len(att.speaker.said) == 1


def test_nothing_waits_longer_than_the_longest_hold(tmp_path):
    att = make(tmp_path)
    att.receive_alerts(webhook(alert("ForgejoDown", "high")))
    run(att.tick())
    att.clock.advance(29 * 60)
    run(att.tick())
    assert att.speaker.said == []
    att.clock.advance(2 * 60)
    run(att.tick())
    assert len(att.speaker.said) == 1


def test_the_hourly_cap_holds_the_third_urgent_alert(tmp_path):
    att = make(tmp_path)
    for n in range(3):
        att.receive_alerts(webhook(alert(f"Alert{n}", "urgent", fp=f"f{n}")))
        run(att.tick())
        att.clock.advance(60)
    assert len(att.speaker.said) == 2


def test_the_bike_breaks_through_a_conversation_and_quiet_hours(tmp_path):
    att = make(tmp_path, clock=Clock(_utc(2)), busy=lambda: True)   # 02:00, mid-conversation
    att.receive_alerts(webhook(alert("MotorcyclePowerCut", "critical", source="swetrack")))
    run(att.tick())
    assert len(att.speaker.said) == 1 and att.speaker.said[0][1] is True


def test_quiet_hours_hold_an_urgent_alert_until_the_morning(tmp_path):
    att = make(tmp_path, clock=Clock(_utc(2)))
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent")))
    run(att.tick())
    assert att.speaker.said == []
    att.clock.t = _utc(7, 1)
    run(att.tick())
    assert len(att.speaker.said) == 1


def test_said_out_loud_to_be_quiet_for_an_hour(tmp_path):
    att = make(tmp_path)
    att.quiet(60)
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent")))
    run(att.tick())
    assert att.speaker.said == []
    att.clock.advance(61 * 60)
    run(att.tick())
    assert len(att.speaker.said) == 1


def test_away_nothing_is_said_and_back_home_one_welcome_back_line(tmp_path):
    ha = FakeHA()
    att = make(tmp_path, ha=ha)
    run(att.tick())                                       # home
    ha.states["sensor.phone_wifi"] = "<not connected>"
    run(att.tick())                                       # off the WiFi: the grace starts
    att.clock.advance(200)
    run(att.tick())                                       # away
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent", fp="n", summary="worker-2 is not ready")))
    att.receive_alerts(webhook(alert("NASVolumeDegraded", "urgent", fp="nas", summary="the NAS volume is degraded")))
    run(att.tick())
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent", fp="n", status="resolved",
                                     summary="worker-2 is not ready")))
    run(att.tick())
    assert att.speaker.said == []
    ha.states["sensor.phone_wifi"] = "Navanda_5G"
    att.clock.advance(60)
    run(att.tick())
    assert len(att.speaker.said) == 1
    text = att.speaker.said[0][0]
    assert text.index("NAS") < text.index("worker-2")     # still firing first
    run(att.tick())
    assert len(att.speaker.said) == 1                     # once


def test_a_resolved_alert_is_said_only_if_its_firing_was(tmp_path):
    att = make(tmp_path)
    att.receive_alerts(webhook(alert("OtaBuildFailed", "warning", status="resolved")))
    run(att.tick())
    att.session_ended()
    run(att.tick())
    assert att.speaker.said == []
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent", summary="worker-2 is not ready")))
    run(att.tick())
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent", status="resolved",
                                     summary="worker-2 is not ready")))
    run(att.tick())
    att.session_ended()
    run(att.tick())
    assert len(att.speaker.said) == 2 and "cleared" in att.speaker.said[1][0]


def test_a_high_alert_that_clears_before_it_was_said_is_never_said(tmp_path):
    att = make(tmp_path)
    att.receive_alerts(webhook(alert("ForgejoDown", "high")))
    run(att.tick())
    att.receive_alerts(webhook(alert("ForgejoDown", "high", status="resolved")))
    run(att.tick())
    att.session_ended()
    run(att.tick())
    assert att.speaker.said == []


def test_the_first_start_does_not_read_out_the_last_two_days_of_news(tmp_path):
    feed = FakeFeed([story(1, "critical", hits={"master": ["k3s"]}, created=500.0)])
    att = make(tmp_path, feed=feed)
    run(att.tick())
    assert att.speaker.said == []
    feed.stories.append(story(2, "critical", hits={"master": ["k3s"]}, created=att.clock() + 1,
                              headline="k3s flaw"))
    att.clock.advance(121)
    run(att.tick())
    assert len(att.speaker.said) == 1 and "k3s flaw" in att.speaker.said[0][0]


def test_a_story_read_in_cybernews_before_it_was_said_is_dropped(tmp_path):
    feed = FakeFeed([])
    att = make(tmp_path, feed=feed)
    run(att.tick())                                       # seeds the cursor
    s = story(3, "high", hits={"kevin-ai": ["Docker"]}, created=att.clock() + 1)
    feed.stories.append(s)
    att.clock.advance(121)
    run(att.tick())                                       # held: high, until a break
    s["read_at"] = att.clock()
    att.clock.advance(121)
    run(att.tick())
    att.session_ended()
    run(att.tick())
    assert att.speaker.said == []


def test_only_the_lease_holder_polls_the_news(tmp_path):
    feed = FakeFeed([])
    dev = make(tmp_path, holder="dev", priority=1, feed=feed)
    pod = make(tmp_path, holder="pod", priority=0, feed=feed, clock=dev.clock)
    run(dev.tick())
    run(pod.tick())
    assert len(feed.asked) == 1


def test_home_assistant_down_means_presence_unknown_and_nothing_spoken(tmp_path):
    ha = FakeHA()
    ha.fail = True
    att = make(tmp_path, ha=ha)
    att.receive_alerts(webhook(alert("NodeNotReady", "urgent")))
    run(att.tick())
    assert att.speaker.said == []


def test_digests_for_the_skills(tmp_path):
    feed = FakeFeed([])
    att = make(tmp_path, feed=feed)
    run(att.tick())
    assert att.alert_digest() == "No alerts are firing, sir."
    att.receive_alerts(webhook(alert("OtaBuildFailed", "warning", summary="the OTA build failed")))
    feed.stories.append(story(4, "medium", headline="Some breach", created=att.clock() + 1))
    att.clock.advance(121)
    run(att.tick())
    assert "the OTA build failed" in att.alert_digest()
    assert "Some breach" in att.news_digest()


# -- the announcer: Piper's voice on the Nest Mini ----------------------------


class FakeVoder:
    available = True

    def speak_or_none(self, text, voice=None):
        return np.zeros(1600, dtype="<i2"), 16000


def test_an_announcement_is_one_play_announcement_with_a_fresh_wav_url(tmp_path):
    ha = FakeHA()
    notified = []

    async def notify(text):
        notified.append(text)
        return "sent"

    ann = Announcer(ha=ha, voder=FakeVoder(), audio_dir=tmp_path, public_url="http://brain:30766",
                    speaker_entity="media_player.living_room_speaker_2", volume=60, notify=notify)
    where = run(ann.say("Sir, worker-2 is not ready.", watch=True))
    assert where == ["nest", "watch"]
    ((domain, service, data),) = ha.calls
    assert (domain, service) == ("music_assistant", "play_announcement")
    assert data["entity_id"] == "media_player.living_room_speaker_2"
    assert data["announce_volume"] == 60
    assert data["url"].startswith("http://brain:30766/announce/") and data["url"].endswith(".wav")
    name = data["url"].rsplit("/", 1)[1]
    assert (tmp_path / name).read_bytes()[:4] == b"RIFF"
    assert notified == ["Sir, worker-2 is not ready."]


def test_the_announcement_waits_for_the_speaker_to_finish(tmp_path):
    """Found on the first real announcement (2026-12-13): Home Assistant
    answers play_announcement only once the line has played. With the 8 s
    default the call timed out, a line that did play counted as failed, and it
    went to the watch as well."""
    ha = FakeHA()
    ann = Announcer(ha=ha, voder=FakeVoder(), audio_dir=tmp_path, public_url="http://b",
                    speaker_entity="media_player.x", volume=60)
    run(ann.say("Sir, a test.", watch=False))
    assert ha.timeouts == [Announcer.PLAY_TIMEOUT_S] and Announcer.PLAY_TIMEOUT_S >= 60


def test_home_assistant_down_falls_back_to_the_watch(tmp_path):
    ha = FakeHA()
    ha.fail = True
    notified = []

    async def notify(text):
        notified.append(text)
        return "sent"

    ann = Announcer(ha=ha, voder=FakeVoder(), audio_dir=tmp_path, public_url="http://brain:30766",
                    speaker_entity="media_player.x", volume=60, notify=notify)
    assert run(ann.say("Sir, Forgejo is down.", watch=False)) == ["watch"]
    assert notified == ["Sir, Forgejo is down."]


def test_old_announcement_files_are_cleaned_up(tmp_path):
    import os
    import time as _t

    old = tmp_path / "old.wav"
    old.write_bytes(b"RIFF")
    os.utime(old, (_t.time() - 3600, _t.time() - 3600))
    ann = Announcer(ha=FakeHA(), voder=FakeVoder(), audio_dir=tmp_path, public_url="http://b",
                    speaker_entity="media_player.x", volume=60)
    run(ann.say("Hello.", watch=False))
    assert not old.exists()


# -- the hooks listener: Alertmanager in, WAV out ----------------------------


def _http(method, url, body=None, headers=None):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _with_hooks(tmp_path, fn, token="s3cret"):
    got = []

    async def main():
        hooks = Hooks(token=token, on_alerts=got.append, audio_dir=tmp_path, host="127.0.0.1", port=0)
        await hooks.start()
        try:
            return await asyncio.to_thread(fn, f"http://127.0.0.1:{hooks.port}"), got
        finally:
            await hooks.stop()

    return asyncio.run(main())


def test_alerts_need_the_bearer_token(tmp_path):
    body = json.dumps(webhook(alert("NodeNotReady", "urgent"))).encode()

    def calls(base):
        return [
            _http("POST", base + "/alerts", body, {"Content-Type": "application/json"})[0],
            _http("POST", base + "/alerts", body, {"Authorization": "Bearer wrong"})[0],
            _http("POST", base + "/alerts", body, {"Authorization": "Bearer s3cret"})[0],
        ]

    codes, got = _with_hooks(tmp_path, calls)
    assert codes == [401, 401, 200]
    assert len(got) == 1 and got[0]["alerts"][0]["labels"]["alertname"] == "NodeNotReady"


def test_no_token_configured_refuses_every_alert(tmp_path):
    body = json.dumps(webhook()).encode()
    codes, got = _with_hooks(
        tmp_path, lambda base: _http("POST", base + "/alerts", body, {"Authorization": "Bearer "})[0],
        token="",
    )
    assert codes == 401 and got == []


def test_bad_json_is_a_400(tmp_path):
    code, got = _with_hooks(
        tmp_path, lambda base: _http("POST", base + "/alerts", b"{nope", {"Authorization": "Bearer s3cret"})[0]
    )
    assert code == 400 and got == []


def test_the_wav_is_served_by_its_unguessable_name_and_nothing_else(tmp_path):
    name = "a" * 32 + ".wav"
    (tmp_path / name).write_bytes(b"RIFFxxxxWAVE")
    (tmp_path / "secret.txt").write_text("no")

    def calls(base):
        return [
            _http("GET", base + "/announce/" + name),
            _http("GET", base + "/announce/" + "b" * 32 + ".wav")[0],
            _http("GET", base + "/announce/../secret.txt")[0],
            _http("GET", base + "/announce/short.wav")[0],
            _http("GET", base + "/healthz"),
        ]

    (wav, missing, escape, short, health), _ = _with_hooks(tmp_path, calls)
    assert wav == (200, b"RIFFxxxxWAVE")
    assert missing == 404 and escape == 404 and short == 404
    assert health[0] == 200


def test_the_hooks_leave_no_thread_behind(tmp_path):
    before = set(threading.enumerate())
    _with_hooks(tmp_path, lambda base: _http("GET", base + "/healthz"))
    leaked = [t for t in threading.enumerate() if t not in before and t.is_alive()]
    assert leaked == []


def test_the_loop_leaves_no_thread_behind(tmp_path):
    before = set(threading.enumerate())
    att = make(tmp_path, feed=FakeFeed([]))

    async def main():
        task = asyncio.ensure_future(att.run(tick_s=0.01))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    leaked = [t for t in threading.enumerate() if t not in before and t.is_alive()]
    assert leaked == []


# -- secrets ---------------------------------------------------------------------


def test_the_home_assistant_token_is_never_logged(tmp_path, caplog):
    import logging

    caplog.set_level(logging.DEBUG)

    class Boom:
        def get(self, *a, **k):
            raise ConnectionError("refused")

        post = get

    ha = HomeAssistant("http://ha:8123", "tok-very-secret", session=Boom())
    assert ha.state("sensor.x") is None
    with pytest.raises(ConnectionError):
        ha.call("light", "turn_on", {})
    assert "tok-very-secret" not in caplog.text


def test_the_sandbox_gets_neither_new_secret(monkeypatch):
    from jarvis.factory.sandbox import sandbox_env

    monkeypatch.setenv("HA_TOKEN", "x")
    monkeypatch.setenv("JARVIS_HOOK_TOKEN", "y")
    env = sandbox_env()
    assert "HA_TOKEN" not in env and "JARVIS_HOOK_TOKEN" not in env
