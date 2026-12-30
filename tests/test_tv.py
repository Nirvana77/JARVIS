"""The `tv` builtin (2026-12-30): "learn how to turn on and off the TV".
Home Assistant's Android TV Remote gives the TV a `remote.*` that is on or
off and can be switched both ways. The entities Music Assistant and Cast make
for the same TV are not it: they can stop what is cast, not wake the screen.

Nothing here reaches Home Assistant: the skill's HTTP session is a fake."""

from __future__ import annotations

import threading
from dataclasses import replace

import pytest
import requests

from jarvis.config import _home_config
from jarvis.core.context import Context
from jarvis.nlu import slots
from jarvis.skills.builtin import tv

REMOTE = "remote.smart_tv_pro"


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeHA:
    def __init__(self, states, *, status=200, fail=None):
        self.states = states
        self.status = status
        self.fail = fail
        self.calls = []
        self.headers = []

    def get(self, url, headers=None, timeout=None):
        self.headers.append(headers)
        if self.fail:
            raise self.fail
        assert url.endswith("/api/states"), url
        return Resp(self.status, self.states)

    def post(self, url, headers=None, json=None, timeout=None):
        self.headers.append(headers)
        self.calls.append((url.split("/api/services/", 1)[1], json))
        return Resp(self.status, [])


def ent(entity, state, name=None, **attributes):
    if name:
        attributes["friendly_name"] = name
    return {"entity_id": entity, "state": state, "attributes": attributes}


#: what Music Assistant had for the TV on 2026-12-30: neither can switch it on
MASS = [
    ent("media_player.googletv5527_3", "idle", "GoogleTV5527", device_class="tv",
        supported_features=131840),
    ent("media_player.googletv5527_2", "unavailable", "GoogleTV5527", device_class="speaker",
        supported_features=7795251),
]


def house(state="on"):
    return [
        ent("switch.desktop_pc", "on", "Desktop PC"),
        ent("light.hallen", "on", "Hallen"),
        *MASS,
        ent(REMOTE, state, "Smart TV Pro"),
    ]


@pytest.fixture
def home_config(config):
    return replace(config, home=replace(config.home, url="http://ha.test:8123/", tv="", tv_mac=""),
                   ha_token="t0k")


def _run(monkeypatch, config, tmp_path, ha, command):
    monkeypatch.setattr(tv, "_session", lambda: ha)
    ctx = Context(say=lambda _t: None, config=config, _data_dir=tmp_path, llm=None)
    return tv.run(ctx, command=command)


# --- what is asked ----------------------------------------------------------

@pytest.mark.parametrize("text,want", [
    ("turn on the tv", "on"),
    ("turn the television on", "on"),
    ("Switch on the T.V.", "on"),
    ("turn the tv back on", "on"),
    ("wake up the tv", "on"),
    ("start the tv", "on"),
    ("turn off the tv", "off"),
    ("Turn off the TV.", "off"),
    ("turn the tv off please", "off"),
    ("shut down the tv", "off"),
    ("turn off the tv on the wall", "off"),
    ("is the tv on", "status"),
    ("is the television off?", "status"),
    ("turn on and off the TV", None),
    ("turn the tv off and on", None),
    ("the tv", None),
])
def test_what_is_asked_is_read_from_the_sentence(text, want):
    assert tv.names_tv(text)
    assert tv.wanted(text) == want


@pytest.mark.parametrize("text", [
    "turn off", "turn off the lights", "turn off my pc", "turn on the tv light",
    "learn how to turn on and off the TV", "how do I turn off the tv",
    "Learn with Edith how to turn off the TV",
])
def test_switches_nothing_unless_told_to_switch_the_tv(home_config, tmp_path, monkeypatch, text):
    ha = FakeHA(house())
    line = _run(monkeypatch, home_config, tmp_path, ha, text)
    assert ha.calls == []
    assert "sir" in line.lower()


def test_neither_or_both_asks_which_and_takes_the_answer():
    for command in ("turn on and off the TV", "the tv"):
        params = {"command": command}
        assert tv.question(params) == "On or off, sir?"
        assert tv.wanted(tv.answered(params, "off, please")["command"]) == "off"
        assert tv.wanted(tv.answered(params, "On.")["command"]) == "on"
        assert tv.answered(params, "never mind") is None
        assert tv.answered(params, "") is None


@pytest.mark.parametrize("command", [
    "turn on the tv", "turn off the tv", "is the tv on", "turn off the lights",
    "learn how to turn on and off the tv"])
def test_a_plain_request_is_not_asked_about(command):
    assert tv.question({"command": command}) is None


# --- off / on / status ------------------------------------------------------

@pytest.mark.parametrize("state,text,service", [
    ("off", "turn on the tv", "remote/turn_on"),
    ("on", "turn off the tv", "remote/turn_off"),
])
def test_switches_the_tv(home_config, tmp_path, monkeypatch, state, text, service):
    ha = FakeHA(house(state))
    line = _run(monkeypatch, home_config, tmp_path, ha, text)
    assert ha.calls == [(service, {"entity_id": REMOTE})]
    assert "tv" in line.lower() and "sir" in line.lower()
    assert all(h["Authorization"] == "Bearer t0k" for h in ha.headers)


@pytest.mark.parametrize("state,text", [("off", "turn off the tv"), ("on", "turn on the tv")])
def test_already_there_says_so_without_calling(home_config, tmp_path, monkeypatch, state, text):
    """The remote's power key is a toggle: pressing it again would undo it."""
    ha = FakeHA(house(state))
    line = _run(monkeypatch, home_config, tmp_path, ha, text)
    assert ha.calls == []
    assert f"already {state}" in line.lower()


def test_a_question_is_answered_and_changes_nothing(home_config, tmp_path, monkeypatch):
    for state in ("on", "off"):
        ha = FakeHA(house(state))
        assert f"is {state}" in _run(monkeypatch, home_config, tmp_path, ha, "is the tv on?").lower()
        assert ha.calls == []


# --- which entity -----------------------------------------------------------

def test_what_only_casts_to_the_tv_is_not_the_tv(home_config, tmp_path, monkeypatch):
    assert tv.find_tv(house(), "")["entity_id"] == REMOTE
    assert tv.find_tv(MASS, "") is None
    ha = FakeHA(MASS)
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn on the tv")
    assert ha.calls == [] and "home assistant" in line.lower()


def test_a_tv_that_is_only_a_media_player(home_config, tmp_path, monkeypatch):
    lg = ent("media_player.lg", "playing", "LG", device_class="tv", supported_features=128 | 256)
    ha = FakeHA([*MASS, lg])
    _run(monkeypatch, home_config, tmp_path, ha, "turn off the tv")
    assert ha.calls == [("media_player/turn_off", {"entity_id": "media_player.lg"})]
    assert tv.is_on(lg) and not tv.is_on({**lg, "state": "standby"})


def test_the_configured_entity_wins(home_config, tmp_path, monkeypatch):
    cfg = replace(home_config, home=replace(home_config.home, tv="switch.old_set"))
    ha = FakeHA([*house(), ent("switch.old_set", "off", "Old set")])
    _run(monkeypatch, cfg, tmp_path, ha, "turn on the tv")
    assert ha.calls == [("switch/turn_on", {"entity_id": "switch.old_set"})]


def test_another_remote_is_not_the_tv():
    assert tv.find_tv([ent("remote.fan", "on", "Bedroom fan")], "") is None


def test_an_unavailable_tv(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house("unavailable"))
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn on the tv")
    assert ha.calls == [] and "can't reach the tv" in line.lower()


MAC = "02:00:00:00:00:01"


@pytest.mark.parametrize("text,calls,words", [
    ("turn on the tv", [("wake_on_lan/send_magic_packet", {"mac": MAC})], "turning the tv on"),
    ("turn off the tv", [], "already off"),
    ("is the tv on?", [], "is off"),
])
def test_a_tv_asleep_off_the_network_is_off_and_is_woken(home_config, tmp_path, monkeypatch,
                                                          text, calls, words):
    """2026-12-30, live: 15 s after it is switched off the TV leaves the
    network, its remote is unavailable, and only a Wake-on-LAN packet turns
    it on."""
    cfg = replace(home_config, home=replace(home_config.home, tv_mac=MAC))
    ha = FakeHA(house("unavailable"))
    line = _run(monkeypatch, cfg, tmp_path, ha, text)
    assert ha.calls == calls and words in line.lower()


def test_a_tv_on_the_network_is_not_sent_a_packet(home_config, tmp_path, monkeypatch):
    cfg = replace(home_config, home=replace(home_config.home, tv_mac=MAC))
    ha = FakeHA(house("off"))
    _run(monkeypatch, cfg, tmp_path, ha, "turn on the tv")
    assert ha.calls == [("remote/turn_on", {"entity_id": REMOTE})]


# --- the plumbing -----------------------------------------------------------

def test_no_home_assistant_configured(home_config, tmp_path, monkeypatch):
    for cfg in (replace(home_config, home=replace(home_config.home, url="")),
                replace(home_config, ha_token=None)):
        ha = FakeHA(house())
        line = _run(monkeypatch, cfg, tmp_path, ha, "turn off the tv")
        assert ha.headers == [] and "home assistant" in line.lower()


def test_unreachable_refused_and_no_token_said(home_config, tmp_path, monkeypatch, caplog):
    caplog.set_level("DEBUG")
    for ha, words in ((FakeHA(house(), fail=requests.ConnectionError("t0k")), "can't reach home assistant"),
                      (FakeHA(house(), status=500), "can't reach home assistant"),
                      (FakeHA(house(), status=401), "refused"),
                      (FakeHA({"odd": 1}), "can't read")):
        line = _run(monkeypatch, home_config, tmp_path, ha, "turn off the tv")
        assert words in line.lower() and "t0k" not in line
    assert "t0k" not in caplog.text


def test_slot_is_the_whole_sentence_and_the_key_is_read():
    assert slots.extract("tv", "jarvis turn off the tv") == {"command": "turn off the tv"}
    assert _home_config({"tv": "remote.tv"}).tv == "remote.tv"
    assert _home_config({"tv_mac": MAC}).tv_mac == MAC
    assert _home_config({}).tv == "" == _home_config({}).tv_mac


def test_leaves_no_thread_behind(home_config, tmp_path, monkeypatch):
    before = set(threading.enumerate())
    _run(monkeypatch, home_config, tmp_path, FakeHA(house()), "turn off the tv")
    assert set(threading.enumerate()) <= before
