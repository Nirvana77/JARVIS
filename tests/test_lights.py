"""The `lights` builtin: "turn off all my home assistant lights" switches every
light Home Assistant knows about, with the `[home] url` and `HA_TOKEN` the
attention loop already uses.

Nothing here reaches Home Assistant: the skill's HTTP session is a fake."""

from __future__ import annotations

import threading
from dataclasses import replace

import pytest
import requests

from jarvis.core.context import Context
from jarvis.nlu import slots
from jarvis.skills.builtin import lights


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
    """Home Assistant's REST API: GET /api/states, POST /api/services/light/*."""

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
        assert url.endswith("/api/states")
        return Resp(self.status, self.states)

    def post(self, url, headers=None, json=None, timeout=None):
        self.headers.append(headers)
        self.calls.append((url.split("/api/services/", 1)[1], json))
        return Resp(self.status, [])


def light(entity, state):
    return {"entity_id": entity, "state": state, "attributes": {}}


HOUSE = [
    light("light.hallway", "on"),
    light("light.bedroom", "on"),
    light("light.kitchen", "off"),
    light("light.porch", "unavailable"),
    {"entity_id": "switch.coffee", "state": "on", "attributes": {}},
    {"entity_id": "sensor.phone", "state": "Navanda_5G", "attributes": {}},
]


@pytest.fixture
def home_config(config):
    return replace(config, home=replace(config.home, url="http://ha.test:8123/"), ha_token="t0k")


def _ctx(config, tmp_path):
    return Context(say=lambda _t: None, config=config, _data_dir=tmp_path, llm=None)


def _run(monkeypatch, config, tmp_path, ha, command):
    monkeypatch.setattr(lights, "_session", lambda: ha)
    return lights.run(_ctx(config, tmp_path), command=command)


def test_turn_off_switches_off_only_the_lights_that_are_on(home_config, tmp_path, monkeypatch):
    ha = FakeHA(HOUSE)
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn off all my home assistant lights")
    assert ha.calls == [("light/turn_off", {"entity_id": ["light.hallway", "light.bedroom"]})]
    assert "2" in line or "two" in line.lower()
    assert "sir" in line.lower()
    # the token goes in the header, and the URL's trailing slash is not doubled
    assert all(h["Authorization"] == "Bearer t0k" for h in ha.headers)


def test_turn_on_switches_on_the_lights_that_are_off(home_config, tmp_path, monkeypatch):
    ha = FakeHA(HOUSE)
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn on all the lights")
    assert ha.calls == [("light/turn_on", {"entity_id": ["light.kitchen"]})]
    assert "on" in line.lower()


def test_nothing_to_do_says_so_without_calling(home_config, tmp_path, monkeypatch):
    ha = FakeHA([light("light.hallway", "off"), light("light.bedroom", "off")])
    line = _run(monkeypatch, home_config, tmp_path, ha, "lights off")
    assert ha.calls == []
    assert "already off" in line.lower()


@pytest.mark.parametrize("text,want", [
    ("turn off all my home assistant lights", "off"),
    ("switch off the lights", "off"),
    ("lights out", "off"),
    ("kill the lights", "off"),
    ("turn all the lights on", "on"),
    ("switch on the lights", "on"),
    ("lights on please", "on"),
])
def test_on_or_off_is_read_from_the_sentence(text, want):
    assert lights.wanted(text) == want


def test_neither_on_nor_off_asks_and_changes_nothing(home_config, tmp_path, monkeypatch):
    ha = FakeHA(HOUSE)
    line = _run(monkeypatch, home_config, tmp_path, ha, "the lights")
    assert ha.calls == []
    assert "on or off" in line.lower()


def test_no_home_assistant_configured(config, tmp_path, monkeypatch):
    for cfg in (replace(config, home=replace(config.home, url=""), ha_token="t"),
                replace(config, home=replace(config.home, url="http://ha"), ha_token=None)):
        ha = FakeHA(HOUSE)
        line = _run(monkeypatch, cfg, tmp_path, ha, "turn off the lights")
        assert ha.calls == [] and ha.headers == []
        assert "home assistant" in line.lower()


def test_unreachable_and_refused(home_config, tmp_path, monkeypatch):
    line = _run(monkeypatch, home_config, tmp_path,
                FakeHA(HOUSE, fail=requests.ConnectionError("down")), "lights off")
    assert "can't reach home assistant" in line.lower()
    line = _run(monkeypatch, home_config, tmp_path, FakeHA(HOUSE, status=401), "lights off")
    assert "refused" in line.lower()


def test_the_token_never_reaches_the_spoken_line_or_the_log(home_config, tmp_path, monkeypatch,
                                                           caplog):
    caplog.set_level("DEBUG")
    _run(monkeypatch, home_config, tmp_path, FakeHA(HOUSE, status=500), "lights off")
    assert "t0k" not in caplog.text


def test_slot_is_the_whole_sentence():
    assert slots.extract("lights", "jarvis turn off all my home assistant lights") == {
        "command": "turn off all my home assistant lights"
    }


def test_leaves_no_thread_behind(home_config, tmp_path, monkeypatch):
    before = set(threading.enumerate())
    _run(monkeypatch, home_config, tmp_path, FakeHA(HOUSE), "lights off")
    assert set(threading.enumerate()) <= before


# --- 2026-12-22: the Voice PE's ring, a light by name, and questions ----------

def named(entity, state, name):
    return {"entity_id": entity, "state": state, "attributes": {"friendly_name": name}}


#: The owner's house as Home Assistant listed it on 2026-12-21: the Voice PE's
#: LED ring is a light entity too, and "turn on master bedroom light" lit it.
REAL = [
    named("light.home_assistant_voice_094ce6_led_ring", "off", "Home Assistant Voice 094ce6 LED Ring"),
    named("light.hallen", "on", "Hallen"),
    named("light.bed_room", "off", "Bed room"),
]


def test_a_device_indicator_ring_is_not_a_light_of_the_house(home_config, tmp_path, monkeypatch):
    ha = FakeHA(REAL)
    _run(monkeypatch, home_config, tmp_path, ha, "turn on all the lights")
    assert ha.calls == [("light/turn_on", {"entity_id": ["light.bed_room"]})]
    ha = FakeHA([dict(s, state="on") for s in REAL])
    _run(monkeypatch, home_config, tmp_path, ha, "turn off all the lights")
    assert ha.calls == [("light/turn_off", {"entity_id": ["light.hallen", "light.bed_room"]})]


@pytest.mark.parametrize("entity,name", [
    ("light.home_assistant_voice_094ce6_led_ring", "Home Assistant Voice 094ce6 LED Ring"),
    ("light.printer_status_led", "Printer status LED"),
    ("light.speaker_indicator", "Speaker indicator"),
])
def test_indicators_are_recognised(entity, name):
    assert lights.is_indicator(named(entity, "on", name))


@pytest.mark.parametrize("entity,name", [("light.hallen", "Hallen"), ("light.bed_room", "Bed room"),
                                         ("light.led_strip", "LED strip"), ("light.kitchen", None)])
def test_room_lights_are_not_indicators(entity, name):
    assert not lights.is_indicator(named(entity, "on", name))


@pytest.mark.parametrize("text", ["Turn on Master bedroom light.", "turn on the bedroom light",
                                  "switch on the bed room lamp"])
def test_a_light_named_switches_only_that_light(home_config, tmp_path, monkeypatch, text):
    ha = FakeHA(REAL)
    line = _run(monkeypatch, home_config, tmp_path, ha, text)
    assert ha.calls == [("light/turn_on", {"entity_id": ["light.bed_room"]})]
    assert line == "I've turned on Bed room, sir."


def test_a_named_light_already_there_says_so(home_config, tmp_path, monkeypatch):
    ha = FakeHA(REAL)
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn on the hallen light")
    assert ha.calls == []
    assert line == "Hallen is already on, sir."


@pytest.mark.parametrize("text", ["What lights is there?", "How many lights are there in my house?",
                                  "which lights are on", "are any lights on?", "what lights do I have"])
def test_a_question_about_the_lights_is_answered_and_changes_nothing(home_config, tmp_path,
                                                                     monkeypatch, text):
    ha = FakeHA(REAL)
    line = _run(monkeypatch, home_config, tmp_path, ha, text)
    assert ha.calls == []
    assert line == "You have 2 lights, sir. Hallen is on, and Bed room is off."


def test_a_question_about_one_light(home_config, tmp_path, monkeypatch):
    ha = FakeHA(REAL)
    line = _run(monkeypatch, home_config, tmp_path, ha, "is the bedroom light on?")
    assert ha.calls == []
    assert line == "Bed room is off, sir."


def test_the_report_when_all_are_off_or_on(home_config, tmp_path, monkeypatch):
    off = [dict(s, state="off") for s in REAL]
    assert _run(monkeypatch, home_config, tmp_path, FakeHA(off), "which lights are on") == \
        "You have 2 lights, sir. They are all off."
    on = [dict(s, state="on") for s in REAL]
    assert _run(monkeypatch, home_config, tmp_path, FakeHA(on), "which lights are on") == \
        "You have 2 lights, sir. They are all on."


def test_unreachable_while_asking(home_config, tmp_path, monkeypatch):
    line = _run(monkeypatch, home_config, tmp_path,
                FakeHA(REAL, fail=requests.ConnectionError("down")), "which lights are on")
    assert "can't reach home assistant" in line.lower()
