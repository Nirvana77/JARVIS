"""Brightness: "adjust the brightness of all the lights" (asked of Edith on
2026-12-30). The `lights` builtin sets a level ("to 50 percent"), steps it
("brighter", "dim the lights", "down by 20 percent"), says how bright the
lights are, and is asked "How bright, sir?" when no level was said.

Nothing here reaches Home Assistant: the HTTP session is `test_lights`' fake."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace

import pytest
import requests

from jarvis.core.orchestrator import Orchestrator
from jarvis.nlu import slots
from jarvis.skills.builtin import lights
from jarvis.skills.registry import BUILTIN_PACKAGE, Registry
from tests.test_lights import FakeHA, _run

ASKED = "adjust the brightness of all the lights"


def lamp(entity, name, pct=None, modes=("color_temp", "hs"), state=None):
    state = state or ("off" if pct is None else "on")
    return {"entity_id": entity, "state": state, "attributes": {
        "friendly_name": name, "supported_color_modes": list(modes),
        "brightness": None if pct is None else round(pct * 255 / 100)}}


RING = lamp("light.home_assistant_voice_094ce6_led_ring", "Home Assistant Voice 094ce6 LED Ring", 40,
            modes=("rgb",))


def house(hall=80, bed=20):
    return [RING, lamp("light.hallen", "Hallen", hall), lamp("light.bed_room", "Bed room", bed)]


@pytest.fixture
def home_config(config):
    return replace(config, home=replace(config.home, url="http://ha.test:8123/"), ha_token="t0k")


# -- what the sentence asks for ------------------------------------------------

@pytest.mark.parametrize("text,level", [
    ("set the brightness of all the lights to 50 percent", 50),
    ("set all the lights to 50%", 50),
    ("adjust the brightness of all the lights to seventy five percent", 75),
    ("set the lights to seventy-five", 75),
    ("turn the brightness on the lights up to 80", 80),
    ("turn the lights down to 20 percent", 20),
    ("turn on the lights at 30%", 30),
    ("turn the bedroom light on to 10 percent", 10),
    ("brightness 40", 40),
    ("set the lights to a hundred percent", 100),
    ("set the lights to one hundred percent", 100),
    ("set the lights to 150 percent", 100),
    ("set the lights to half brightness", 50),
    ("lights at full brightness", 100),
    ("set the lights to maximum", 100),
    ("make the lights as bright as possible", 100),
    ("turn the lights all the way down", 1),
    ("set the lights to minimum brightness", 1),
    ("darken the lights to 20 percent", 20),
    ("set the lights to zero percent", 0),
    ("set the brightness of light 2 to 40 percent", 40),
])
def test_a_level_is_read_from_the_sentence(text, level):
    assert lights.brightness(text) == ("to", level)


@pytest.mark.parametrize("text,step", [
    ("dim the lights", -25),
    ("make the lights brighter", 25),
    ("make the lights a bit dimmer", -10),
    ("make the bedroom light a little brighter", 10),
    ("turn the lights up", 25),
    ("turn down the lights", -25),
    ("increase the brightness", 25),
    ("lower the brightness of all the lights", -25),
    ("raise the brightness by 20 percent", 20),
    ("lower the brightness by 15", -15),
    ("dim the lights by ten percent", -10),
])
def test_a_step_is_read_from_the_sentence(text, step):
    assert lights.brightness(text) == ("by", step)


@pytest.mark.parametrize("text", [ASKED, "change the brightness", "set the brightness of the lights"])
def test_brightness_without_a_level(text):
    assert lights.brightness(text) == ("ask", 0)


@pytest.mark.parametrize("text", [
    "turn off all the lights", "turn on the lights", "lights out", "kill the lights", "the lights",
    "darken the lights", "turn on the lights in 5 minutes", "turn on the lights at 10 pm",
    "turn off half the lights", "turn on the lights down the hall", "turn on the lights upstairs",
    "turn down the music", "turn it up", "shut the lights down",
])
def test_these_are_not_about_brightness(text):
    assert lights.brightness(text) is None


# -- setting it ----------------------------------------------------------------

def test_a_level_sets_every_light_of_the_house(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house())
    line = _run(monkeypatch, home_config, tmp_path, ha, ASKED + " to 50 percent")
    assert ha.calls == [("light/turn_on", {"entity_id": ["light.hallen", "light.bed_room"],
                                           "brightness_pct": 50})]
    assert line == "I've set 2 lights to 50 percent, sir."


def test_a_named_light_alone(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house(bed=None))
    line = _run(monkeypatch, home_config, tmp_path, ha, "set the bedroom light to 30 percent")
    assert ha.calls == [("light/turn_on", {"entity_id": ["light.bed_room"], "brightness_pct": 30})]
    assert line == "I've set Bed room to 30 percent, sir."


def test_zero_is_off(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house(bed=None))
    line = _run(monkeypatch, home_config, tmp_path, ha, "set the lights to zero percent")
    assert ha.calls == [("light/turn_off", {"entity_id": ["light.hallen"]})]
    assert "off" in line


def test_a_step_moves_each_light_from_where_it_is(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house(80, 20))
    line = _run(monkeypatch, home_config, tmp_path, ha, "make the lights brighter")
    assert ha.calls == [
        ("light/turn_on", {"entity_id": ["light.hallen"], "brightness_pct": 100}),
        ("light/turn_on", {"entity_id": ["light.bed_room"], "brightness_pct": 45})]
    assert line == "I've brightened 2 lights, sir."


def test_dimming_never_switches_a_light_off(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house(15, 15))
    line = _run(monkeypatch, home_config, tmp_path, ha, "dim the lights")
    assert ha.calls == [("light/turn_on", {"entity_id": ["light.hallen", "light.bed_room"],
                                           "brightness_pct": 1})]
    assert line == "I've dimmed 2 lights to 1 percent, sir."


def test_a_step_leaves_a_light_that_is_off_alone(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house(hall=None, bed=20))
    line = _run(monkeypatch, home_config, tmp_path, ha, "make the lights brighter")
    assert ha.calls == [("light/turn_on", {"entity_id": ["light.bed_room"], "brightness_pct": 45})]
    assert line == "I've brightened the one light to 45 percent, sir."
    ha = FakeHA(house(None, None))
    assert _run(monkeypatch, home_config, tmp_path, ha, "dim the lights") == "The lights are off, sir."
    assert ha.calls == []


def test_a_step_with_nowhere_to_go(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house(100, 100))
    assert _run(monkeypatch, home_config, tmp_path, ha, "brighten the lights") == \
        "That is as bright as they go, sir."
    ha = FakeHA(house(1, 1))
    assert _run(monkeypatch, home_config, tmp_path, ha, "dim the bedroom light") == \
        "That is as dim as it goes, sir."
    assert ha.calls == []


def test_lights_that_cannot_dim_or_be_reached_are_left_alone(home_config, tmp_path, monkeypatch):
    states = house() + [lamp("light.porch", "Porch", state="unavailable"),
                        lamp("light.shed", "Shed", state="on", modes=("onoff",))]
    ha = FakeHA(states)
    _run(monkeypatch, home_config, tmp_path, ha, "set the lights to 50 percent")
    assert ha.calls[0][1]["entity_id"] == ["light.hallen", "light.bed_room"]
    ha = FakeHA(states)
    assert _run(monkeypatch, home_config, tmp_path, ha, "set the shed light to 50 percent") == \
        "Shed can't be dimmed, sir."
    assert _run(monkeypatch, home_config, tmp_path, ha, "set the porch light to 50 percent") == \
        "Home Assistant can't reach Porch, sir."
    assert ha.calls == []


def test_how_bright_is_answered_and_changes_nothing(home_config, tmp_path, monkeypatch):
    for text in ("how bright are the lights", "what is the brightness of the lights"):
        ha = FakeHA(house(80, None))
        line = _run(monkeypatch, home_config, tmp_path, ha, text)
        assert ha.calls == []
        assert line == "Hallen is at 80 percent and Bed room is off, sir."
    assert _run(monkeypatch, home_config, tmp_path, FakeHA(house()), "how bright is the bedroom light") \
        == "Bed room is at 20 percent, sir."


def test_no_level_and_nobody_to_ask(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house())
    assert _run(monkeypatch, home_config, tmp_path, ha, ASKED) == "How bright, sir?"
    assert ha.calls == []


def test_unreachable(home_config, tmp_path, monkeypatch):
    ha = FakeHA(house(), fail=requests.ConnectionError("down"))
    assert "can't reach home assistant" in \
        _run(monkeypatch, home_config, tmp_path, ha, "dim the lights").lower()


# -- asking for the level --------------------------------------------------------

@pytest.mark.parametrize("answer,want", [
    ("50 percent", ("to", 50)), ("Fifty.", ("to", 50)), ("to about 30", ("to", 30)),
    ("half", ("to", 50)), ("full", ("to", 100)), ("a hundred", ("to", 100)),
    ("a bit brighter", ("by", 10)), ("dimmer", ("by", -25)), ("maximum please", ("to", 100)),
])
def test_the_answer_completes_the_command(answer, want):
    params = lights.answered({"command": ASKED}, answer)
    assert lights.brightness(params["command"]) == want


def test_the_answer_keeps_the_light_that_was_named():
    params = lights.answered({"command": "change the brightness of the bedroom light"}, "forty")
    assert "bedroom" in params["command"]


@pytest.mark.parametrize("answer", ["", "banana", "never mind", "in 5 minutes"])
def test_an_answer_without_a_level(answer):
    assert lights.answered({"command": ASKED}, answer) is None


def test_only_a_command_without_a_level_is_asked_about():
    assert lights.question({"command": ASKED}) == "How bright, sir?"
    for text in ("dim the lights", "lights off", "set the lights to 50 percent", "how bright are the lights"):
        assert lights.question({"command": text}) is None


def _orch(config, tmp_path, answers):
    orch = Orchestrator.__new__(Orchestrator)
    orch.registry = Registry.discover(replace(config, data_dir=tmp_path), packages=(BUILTIN_PACKAGE,))
    asked, spoken = [], []

    async def ask(prompt):
        asked.append(prompt)
        return answers.pop(0)

    async def speak(line):
        spoken.append(line)

    async def phrase(line, *_a):
        return line

    orch._ask, orch._speak, orch._phrase = ask, speak, phrase
    return orch, asked, spoken


def test_the_orchestrator_asks_and_uses_the_answer(config, tmp_path):
    orch, asked, spoken = _orch(config, tmp_path, ["forty percent", "banana"])
    params = asyncio.run(orch._fill_missing("lights", {"command": ASKED}))
    assert asked == ["How bright, sir?"]
    assert lights.brightness(params["command"]) == ("to", 40)
    assert asyncio.run(orch._fill_missing("lights", {"command": ASKED})) is None
    assert spoken == ["I didn't catch that, sir."]


def test_a_skill_with_nothing_to_ask_is_not_held_up(config, tmp_path):
    orch, asked, _spoken = _orch(config, tmp_path, [])
    for label, params in (("lights", {"command": "lights off"}), ("clock", {}), ("search", {"query": "x"})):
        assert asyncio.run(orch._fill_missing(label, params)) == params
    assert asked == []


def test_a_question_that_raises_does_not_cost_the_turn(config, tmp_path, monkeypatch):
    orch, asked, _spoken = _orch(config, tmp_path, [])

    def boom(_params):
        raise RuntimeError("x")

    monkeypatch.setattr(orch.registry._skills["lights"], "question", boom)
    assert asyncio.run(orch._fill_missing("lights", {"command": ASKED})) == {"command": ASKED}
    assert asked == []


def test_the_slot_keeps_the_level():
    assert slots.extract("lights", "Jarvis, set all the lights to 50%.")["command"] == \
        "set all the lights to 50%"


def test_leaves_no_thread_behind(home_config, tmp_path, monkeypatch):
    before = set(threading.enumerate())
    _run(monkeypatch, home_config, tmp_path, FakeHA(house()), "dim the lights")
    assert set(threading.enumerate()) <= before
