"""The `music` builtin (2026-12-20): "Turn off the music." on the Voice PE
was not understood, three times, while Music Assistant played on the living
room's Nest. It pauses every music player that is playing (paused, not
stopped, so "resume the music" can carry on), and leaves the TV alone.

Nothing here reaches Home Assistant: the skill's HTTP session is a fake."""

from __future__ import annotations

from dataclasses import replace

import pytest

from jarvis.core.context import Context
from jarvis.nlu import slots
from jarvis.skills.builtin import music
from tests.test_lights import FakeHA


def player(entity, state, **attributes):
    return {"entity_id": entity, "state": state, "attributes": attributes}


HOUSE = [
    player("media_player.living_room_speaker_2", "playing", mass_player_type="player",
           media_title="Would Anyone Care"),
    player("media_player.home_assistant_voice_094ce6", "idle", mass_player_type="player"),
    player("media_player.kitchen", "paused", media_content_type="music"),
    # a film on the TV is not music
    player("media_player.googletv5527_3", "playing", media_content_type="movie"),
    player("media_player.googletv5527_2", "unavailable"),
    {"entity_id": "light.hallway", "state": "on", "attributes": {}},
]


@pytest.fixture
def home_config(config):
    return replace(config, home=replace(config.home, url="http://ha.test:8123/"), ha_token="t0k")


def _run(monkeypatch, config, tmp_path, ha, command):
    monkeypatch.setattr(music, "_session", lambda: ha)
    ctx = Context(say=lambda _t: None, config=config, _data_dir=tmp_path, llm=None)
    return music.run(ctx, command=command)


def test_turn_off_the_music_pauses_what_plays(home_config, tmp_path, monkeypatch):
    ha = FakeHA(HOUSE)
    line = _run(monkeypatch, home_config, tmp_path, ha, "Turn off the music.")
    assert ha.calls == [("media_player/media_pause",
                         {"entity_id": ["media_player.living_room_speaker_2"]})]
    assert "sir" in line.lower()
    assert all(h["Authorization"] == "Bearer t0k" for h in ha.headers)


def test_resume_plays_what_was_paused(home_config, tmp_path, monkeypatch):
    ha = FakeHA(HOUSE)
    _run(monkeypatch, home_config, tmp_path, ha, "resume the music")
    assert ha.calls == [("media_player/media_play", {"entity_id": ["media_player.kitchen"]})]


def test_no_music_playing_says_so_without_calling(home_config, tmp_path, monkeypatch):
    ha = FakeHA([player("media_player.living_room_speaker_2", "idle", mass_player_type="player"),
                 player("media_player.googletv5527_3", "playing", media_content_type="movie")])
    line = _run(monkeypatch, home_config, tmp_path, ha, "stop the music")
    assert ha.calls == []
    assert "no music" in line.lower()


def test_nothing_paused_to_resume(home_config, tmp_path, monkeypatch):
    ha = FakeHA([player("media_player.living_room_speaker_2", "playing", mass_player_type="player")])
    line = _run(monkeypatch, home_config, tmp_path, ha, "turn the music back on")
    assert ha.calls == []
    assert "nothing" in line.lower()


@pytest.mark.parametrize("text,want", [
    ("turn off the music", "stop"),
    ("Can you turn off the music on the assistant?", "stop"),
    ("stop the music", "stop"),
    ("pause the music", "stop"),
    ("stop playing", "stop"),
    ("kill the music", "stop"),
    ("resume the music", "resume"),
    ("turn the music back on", "resume"),
    ("unpause the music", "resume"),
    ("continue the music", "resume"),
    ("turn the music on again", "resume"),
])
def test_stop_or_resume_is_read_from_the_sentence(text, want):
    assert music.wanted(text) == want


def test_neither_asks(home_config, tmp_path, monkeypatch):
    ha = FakeHA(HOUSE)
    line = _run(monkeypatch, home_config, tmp_path, ha, "the music")
    assert ha.calls == [] and line.endswith("?")


def test_without_home_assistant_it_says_so(config, tmp_path, monkeypatch):
    cfg = replace(config, home=replace(config.home, url=""), ha_token="")
    line = _run(monkeypatch, cfg, tmp_path, FakeHA(HOUSE), "stop the music")
    assert "home assistant" in line.lower()


def test_home_assistant_down(home_config, tmp_path, monkeypatch):
    import requests

    line = _run(monkeypatch, home_config, tmp_path, FakeHA(HOUSE, fail=requests.ConnectionError()),
                "stop the music")
    assert "can't reach" in line.lower()


def test_refused(home_config, tmp_path, monkeypatch):
    line = _run(monkeypatch, home_config, tmp_path, FakeHA(HOUSE, status=401), "stop the music")
    assert "refused" in line.lower()


def test_the_whole_sentence_is_the_slot():
    assert slots.extract("music", "turn off the music on my home assistant")["command"] \
        .lower().startswith("turn off the music")
