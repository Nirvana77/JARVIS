"""The `pc` builtin (2026-12-24): "turn off my PC and turn it back on or
restart it using the home assistant". Home Assistant has the desktop as a
switch (`switch.desktop_pc`: on = a Wake-on-LAN packet, off = its shutdown
command); a restart is a Home Assistant script that turns it off, waits until
it is down and turns it on again, so the skill never waits for it.

Nothing here reaches Home Assistant: the skill's HTTP session is a fake."""

from __future__ import annotations

import threading
from dataclasses import replace

import pytest
import requests

from jarvis.config import _home_config
from jarvis.core.context import Context
from jarvis.nlu import slots
from jarvis.skills.builtin import pc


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
    """GET /api/states, POST /api/services/<domain>/<service> and
    POST /api/config/script/config/<id>."""

    def __init__(self, states, *, status=200, fail=None):
        self.states = states
        self.status = status
        self.fail = fail
        self.calls = []
        self.created = []
        self.headers = []

    def get(self, url, headers=None, timeout=None):
        self.headers.append(headers)
        if self.fail:
            raise self.fail
        assert url.endswith("/api/states"), url
        return Resp(self.status, self.states)

    def post(self, url, headers=None, json=None, timeout=None):
        self.headers.append(headers)
        if "/api/config/script/config/" in url:
            self.created.append((url.rsplit("/", 1)[1], json))
            return Resp(self.status, {"result": "ok"})
        self.calls.append((url.split("/api/services/", 1)[1], json))
        return Resp(self.status, [])


def ent(entity, state, name=None):
    return {"entity_id": entity, "state": state,
            "attributes": {"friendly_name": name} if name else {}}


def house(pc_state="on", script=True):
    """The owner's Home Assistant as it listed it on 2026-12-24."""
    states = [
        ent("switch.home_assistant_voice_094ce6_mute", "off", "Home Assistant Voice 094ce6 Mute"),
        ent("switch.roborock_qrevo_do_not_disturb", "on", "Roborock Qrevo Do not disturb"),
        ent("switch.desktop_pc", pc_state, "Desktop PC"),
        ent("light.hallen", "on", "Hallen"),
    ]
    if script:
        states.append(ent("script.restart_desktop_pc", "off", "Restart Desktop PC"))
    return states


@pytest.fixture
def home_config(config):
    return replace(config, home=replace(config.home, url="http://ha.test:8123/"), ha_token="t0k")


def _ctx(config, tmp_path):
    return Context(say=lambda _t: None, config=config, _data_dir=tmp_path, llm=None)


def _run(monkeypatch, config, tmp_path, ha, command):
    monkeypatch.setattr(pc, "_session", lambda: ha)
    return pc.run(_ctx(config, tmp_path), command=command)


# --- what is asked ----------------------------------------------------------

@pytest.mark.parametrize("text,want", [
    ("turn off my PC and turn it back on", "restart"),
    ("turn off my pc and turn it back on or restart it using the home assistant", "restart"),
    ("restart my pc", "restart"),
    ("restart my computer", "restart"),
    ("reboot the desktop", "restart"),
    ("power cycle my pc", "restart"),
    ("turn off my pc", "off"),
    ("shut down my computer", "off"),
    ("shutdown the pc", "off"),
    ("power off my desktop", "off"),
    ("switch my pc off", "off"),
    ("turn on my pc", "on"),
    ("turn my computer back on", "on"),
    ("wake up my pc", "on"),
    ("boot my computer", "on"),
    ("start my pc", "on"),
    ("power on the desktop", "on"),
    ("is my pc on", "status"),
    ("is the computer running?", "status"),
])
def test_what_is_asked_is_read_from_the_sentence(text, want):
    assert pc.wanted(text) == want


@pytest.mark.parametrize("text", ["turn off", "turn off the lights", "restart", "shut it down"])
def test_a_sentence_that_names_no_computer_switches_nothing(home_config, tmp_path, monkeypatch,
                                                            text):
    """A misheard or misclassified sentence must never shut the PC down."""
    ha = FakeHA(house())
    line = _run(monkeypatch, home_config, tmp_path, ha, text)
    assert ha.calls == [] and ha.created == []
    assert "pc" in line.lower() and "sir" in line.lower()


def test_neither_on_off_nor_restart_asks(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house())
    line = _run(monkeypatch, home_config, tmp_path, ha, "my pc")
    assert ha.calls == []
    assert "off" in line.lower() and "restart" in line.lower()


@pytest.mark.parametrize("text", [
    "Learn with Edith how to fix the PC and turn it back on and off again",  # 2026-12-28
    "learn how to turn off my PC",
    "teach yourself to restart my PC",
    "how do I turn off my PC",
])
def test_a_sentence_about_learning_switches_nothing(home_config, tmp_path, monkeypatch, text):
    """2026-12-28, the Voice PE: a request to learn about the PC reached this
    skill and shut the PC down."""
    ha = FakeHA(house("on"))
    line = _run(monkeypatch, home_config, tmp_path, ha, text)
    assert ha.calls == [] and ha.created == []
    assert "sir" in line.lower()


# --- off / on ---------------------------------------------------------------

def test_turn_off_switches_the_pc_off(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house("on"))
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn off my pc")
    assert ha.calls == [("switch/turn_off", {"entity_id": "switch.desktop_pc"})]
    assert "desktop pc" in line.lower() and "sir" in line.lower()
    assert all(h["Authorization"] == "Bearer t0k" for h in ha.headers)


def test_turn_on_wakes_the_pc(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house("off"))
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn on my computer")
    assert ha.calls == [("switch/turn_on", {"entity_id": "switch.desktop_pc"})]
    assert "on" in line.lower()


@pytest.mark.parametrize("state,text", [("off", "turn off my pc"), ("on", "turn on my pc")])
def test_already_there_says_so_without_calling(home_config, tmp_path, monkeypatch, state, text):
    ha = FakeHA(house(state))
    line = _run(monkeypatch, home_config, tmp_path, ha, text)
    assert ha.calls == []
    assert f"already {state}" in line.lower()


# --- restart ----------------------------------------------------------------

def test_restart_runs_the_restart_script_and_does_not_wait(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house("on"))
    line = _run(monkeypatch, home_config, tmp_path, ha, "restart my pc")
    assert ha.calls == [("script/turn_on", {"entity_id": "script.restart_desktop_pc"})]
    assert ha.created == []
    assert "restart" in line.lower() and "sir" in line.lower()


def test_restart_creates_the_script_when_home_assistant_has_none(home_config, tmp_path,
                                                                 monkeypatch):
    ha = FakeHA(house("on", script=False))
    _run(monkeypatch, home_config, tmp_path, ha, "turn off my pc and turn it back on")
    assert [c[0] for c in ha.created] == ["restart_desktop_pc"]
    body = ha.created[0][1]
    actions = [s.get("action") for s in body["sequence"] if "action" in s]
    assert actions == ["switch.turn_off", "switch.turn_on"]
    assert "switch.desktop_pc" in str(body["sequence"])
    # it waits for the PC to be off before waking it again
    assert any("wait_template" in s for s in body["sequence"])
    assert ha.calls == [("script/turn_on", {"entity_id": "script.restart_desktop_pc"})]


def test_restart_when_the_pc_is_off_just_turns_it_on(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house("off"))
    line = _run(monkeypatch, home_config, tmp_path, ha, "restart my pc")
    assert ha.calls == [("switch/turn_on", {"entity_id": "switch.desktop_pc"})]
    assert "was off" in line.lower()


# --- which switch -----------------------------------------------------------

def test_the_configured_switch_wins(home_config, tmp_path, monkeypatch):
    cfg = replace(home_config, home=replace(home_config.home, pc="switch.gaming_rig"))
    ha = FakeHA(house() + [ent("switch.gaming_rig", "on", "Gaming rig")])
    _run(monkeypatch, cfg, tmp_path, ha, "turn off my pc")
    assert ha.calls == [("switch/turn_off", {"entity_id": "switch.gaming_rig"})]


def test_the_pc_switch_is_found_by_its_name():
    assert pc.find_switch(house(), "")["entity_id"] == "switch.desktop_pc"
    assert pc.find_switch([ent("switch.office", "on", "Office computer")], "")["entity_id"] == \
        "switch.office"
    assert pc.find_switch([ent("switch.home_assistant_voice_094ce6_mute", "off", "Mute")], "") \
        is None


def test_no_pc_in_home_assistant_says_so(home_config, tmp_path, monkeypatch):
    ha = FakeHA([ent("light.hallen", "on", "Hallen")])
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn off my pc")
    assert ha.calls == []
    assert "home assistant" in line.lower()


def test_an_unavailable_pc_switch(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house("unavailable"))
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn off my pc")
    assert ha.calls == []
    assert "can't reach" in line.lower()


def test_a_question_is_answered_and_changes_nothing(home_config, tmp_path, monkeypatch):
    for state in ("on", "off"):
        ha = FakeHA(house(state))
        line = _run(monkeypatch, home_config, tmp_path, ha, "is my pc on?")
        assert ha.calls == [] and ha.created == []
        assert f"is {state}" in line.lower()


# --- the plumbing, as the lights have it -------------------------------------

def test_no_home_assistant_configured(config, tmp_path, monkeypatch):
    for cfg in (replace(config, home=replace(config.home, url=""), ha_token="t"),
                replace(config, home=replace(config.home, url="http://ha"), ha_token=None)):
        ha = FakeHA(house())
        line = _run(monkeypatch, cfg, tmp_path, ha, "turn off my pc")
        assert ha.calls == [] and ha.headers == []
        assert "home assistant" in line.lower()


def test_unreachable_and_refused(home_config, tmp_path, monkeypatch):
    line = _run(monkeypatch, home_config, tmp_path,
                FakeHA(house(), fail=requests.ConnectionError("down")), "turn off my pc")
    assert "can't reach home assistant" in line.lower()
    line = _run(monkeypatch, home_config, tmp_path, FakeHA(house(), status=401), "turn off my pc")
    assert "refused" in line.lower()


def test_the_token_never_reaches_the_spoken_line_or_the_log(home_config, tmp_path, monkeypatch,
                                                           caplog):
    caplog.set_level("DEBUG")
    line = _run(monkeypatch, home_config, tmp_path, FakeHA(house(), status=500), "restart my pc")
    assert "t0k" not in caplog.text and "t0k" not in line


def test_slot_is_the_whole_sentence():
    assert slots.extract("pc", "jarvis restart my pc") == {"command": "restart my pc"}


def test_pc_is_read_from_the_config():
    assert _home_config({"pc": "switch.desktop_pc"}).pc == "switch.desktop_pc"
    assert _home_config({}).pc == ""


def test_leaves_no_thread_behind(home_config, tmp_path, monkeypatch):
    before = set(threading.enumerate())
    _run(monkeypatch, home_config, tmp_path, FakeHA(house(script=False)), "restart my pc")
    assert set(threading.enumerate()) <= before
