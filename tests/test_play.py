"""The `play` builtin through Music Assistant (2026-12-20). On the Voice PE,
"Play my YouTube playlist called Gaming on YouTube Music." answered "Playing
… on YouTube, sir." and nothing played: the skill opened a web browser, in a
pod that has none. It now plays through Home Assistant's Music Assistant: a
playlist of the owner's own library first (its name loosely: the playlist is
spelled "Gameing"), else the best of a search, in the room it was asked from.

Nothing here reaches Home Assistant: the skill's HTTP session is a fake."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import requests

from jarvis.core.context import Context
from jarvis.skills.builtin import play
from tests.test_lights import Resp

NEST = "media_player.living_room_speaker_2"
VPE = "media_player.home_assistant_voice_094ce6"

LIBRARY = [
    {"name": "Gameing", "uri": "library://playlist/12", "media_type": "playlist"},
    {"name": "Rock", "uri": "library://playlist/11", "media_type": "playlist"},
    {"name": "Sofft", "uri": "library://playlist/14", "media_type": "playlist"},
    {"name": "Baldurs Gate", "uri": "library://playlist/13", "media_type": "playlist"},
]

SEARCH = {
    "artists": [{"name": "The Beatles", "uri": "ytmusic://artist/beatles", "media_type": "artist"}],
    "albums": [{"name": "Abbey Road", "uri": "ytmusic://album/abbey", "media_type": "album"}],
    "tracks": [{"name": "Take Five", "uri": "ytmusic://track/take5", "media_type": "track",
                "artists": [{"name": "Dave Brubeck"}]}],
    "playlists": [{"name": "Jazz Classics", "uri": "ytmusic://playlist/jazz", "media_type": "playlist"}],
}


class FakeMA:
    """Home Assistant's REST API, as far as Music Assistant goes."""

    def __init__(self, *, library=LIBRARY, search=SEARCH, status=200, fail=None):
        self.library, self.search, self.status, self.fail = library, search, status, fail
        self.played = []
        self.searched = []
        self.headers = []

    def get(self, url, headers=None, timeout=None):
        self.headers.append(headers)
        if self.fail:
            raise self.fail
        assert url.endswith("/api/config/config_entries/entry")
        return Resp(self.status, [{"domain": "cast", "entry_id": "c1"},
                                  {"domain": "music_assistant", "entry_id": "ma1"}])

    def post(self, url, headers=None, json=None, timeout=None):
        self.headers.append(headers)
        if self.fail:
            raise self.fail
        service = url.split("/api/services/", 1)[1]
        if service.startswith("music_assistant/get_library"):
            assert "return_response" in service and json["config_entry_id"] == "ma1"
            return Resp(self.status, {"service_response": {"items": self.library}})
        if service.startswith("music_assistant/search"):
            self.searched.append(json)
            return Resp(self.status, {"service_response": self.search})
        assert service == "music_assistant/play_media"
        self.played.append(json)
        return Resp(self.status, [])


@pytest.fixture
def home_config(config):
    return replace(config, home=replace(config.home, url="http://ha.test:8123/", speaker=NEST,
                                        music_players={"voice-pe": VPE, "bedroom": VPE,
                                                       "living room": NEST}),
                   ha_token="t0k")


def _run(monkeypatch, config, tmp_path, ma, query, device="livingroom"):
    monkeypatch.setattr(play, "_session", lambda: ma)
    ctx = Context(say=lambda _t: None, config=config, _data_dir=tmp_path, llm=None,
                  memory=SimpleNamespace(device=device))
    return play.run(ctx, query=query)


def test_my_playlist_by_its_name_loosely_in_the_room_asked_from(home_config, tmp_path, monkeypatch):
    ma = FakeMA()
    line = _run(monkeypatch, home_config, tmp_path, ma,
                "my YouTube playlist called Gaming on YouTube Music", device="voice-pe")
    assert ma.played == [{"entity_id": [VPE], "media_id": "library://playlist/12",
                          "media_type": "playlist"}]
    assert ma.searched == [], "found in the library: no search"
    assert "Gameing" in line and "sir" in line.lower()
    assert all(h["Authorization"] == "Bearer t0k" for h in ma.headers)


def test_a_device_without_a_player_of_its_own_plays_on_the_default(home_config, tmp_path, monkeypatch):
    ma = FakeMA()
    _run(monkeypatch, home_config, tmp_path, ma, "rock", device="watch")
    assert ma.played[0]["entity_id"] == [NEST]
    assert ma.played[0]["media_id"] == "library://playlist/11"


def test_everywhere_plays_on_every_player(home_config, tmp_path, monkeypatch):
    ma = FakeMA()
    line = _run(monkeypatch, home_config, tmp_path, ma, "the gaming playlist on the whole system")
    assert sorted(ma.played[0]["entity_id"]) == sorted([NEST, VPE])
    assert "everywhere" in line.lower()


def test_a_room_named_in_the_sentence(home_config, tmp_path, monkeypatch):
    ma = FakeMA()
    _run(monkeypatch, home_config, tmp_path, ma, "sofft in the bedroom", device="livingroom")
    assert ma.played[0]["entity_id"] == [VPE]
    assert ma.played[0]["media_id"] == "library://playlist/14"


def test_not_in_the_library_it_is_searched(home_config, tmp_path, monkeypatch):
    ma = FakeMA()
    line = _run(monkeypatch, home_config, tmp_path, ma, "some jazz")
    assert ma.searched and ma.searched[0]["name"] == "jazz"
    # no artist or playlist by that name: the best track, and more like it
    assert ma.played == [{"entity_id": [NEST], "media_id": "ytmusic://track/take5",
                          "media_type": "track", "radio_mode": True}]
    assert "Take Five" in line


def test_an_artist_by_name(home_config, tmp_path, monkeypatch):
    ma = FakeMA()
    _run(monkeypatch, home_config, tmp_path, ma, "the beatles")
    assert ma.played[0]["media_id"] == "ytmusic://artist/beatles"
    assert ma.played[0]["media_type"] == "artist"


def test_the_kind_asked_for_is_the_kind_played(home_config, tmp_path, monkeypatch):
    ma = FakeMA()
    _run(monkeypatch, home_config, tmp_path, ma, "the album abbey road")
    assert ma.searched[0]["media_type"] == ["album"]
    assert ma.played[0]["media_id"] == "ytmusic://album/abbey"


def test_a_playlist_with_no_name_is_asked_for(home_config, tmp_path, monkeypatch):
    """"Start the playlist on YouTube on the whole system." (2026-12-20)."""
    ma = FakeMA()
    line = _run(monkeypatch, home_config, tmp_path, ma, "Start the playlist on YouTube on the whole system")
    assert ma.played == []
    assert line.endswith("?") and "playlist" in line.lower()


def test_nothing_found(home_config, tmp_path, monkeypatch):
    ma = FakeMA(search={"artists": [], "albums": [], "tracks": [], "playlists": []})
    line = _run(monkeypatch, home_config, tmp_path, ma, "zzqx flurb")
    assert ma.played == []
    assert "couldn't find" in line.lower()


def test_home_assistant_down(home_config, tmp_path, monkeypatch):
    line = _run(monkeypatch, home_config, tmp_path, FakeMA(fail=requests.ConnectionError()), "rock")
    assert "can't reach" in line.lower()


def test_refused(home_config, tmp_path, monkeypatch):
    line = _run(monkeypatch, home_config, tmp_path, FakeMA(status=401), "rock")
    assert "refused" in line.lower()


def test_without_home_assistant_it_is_a_youtube_search_as_before(config, tmp_path, monkeypatch):
    cfg = replace(config, home=replace(config.home, url=""), ha_token="")
    seen = {}
    monkeypatch.setattr(play.webbrowser, "open", lambda url: seen.setdefault("url", url))
    line = _run(monkeypatch, cfg, tmp_path, FakeMA(), "lofi")
    assert "youtube.com" in seen["url"] and "lofi" in line


def test_nothing_asked(home_config, tmp_path, monkeypatch):
    line = _run(monkeypatch, home_config, tmp_path, FakeMA(), "")
    assert line.endswith("?")


@pytest.mark.parametrize("text,name,kind,where", [
    ("my YouTube playlist called Gaming on YouTube Music", "Gaming", "playlist", None),
    ("Start the playlist on YouTube on the whole system", "", "playlist", "everywhere"),
    ("some jazz", "jazz", None, None),
    ("the beatles in the bedroom", "the beatles", None, "bedroom"),
    ("the album abbey road please", "abbey road", "album", None),
    ("songs by queen everywhere", "queen", "artist", "everywhere"),
    ("rock in the living room", "rock", None, "living room"),
])
def test_what_and_where_are_read_from_the_sentence(text, name, kind, where):
    asked = play.parse(text, rooms=("bedroom", "living room", "voice-pe"))
    assert (asked.name, asked.kind, asked.where) == (name, kind, where)


def test_music_players_is_read_from_the_config():
    from jarvis.config import _home_config

    home = _home_config({"music_players": {"voice-pe": VPE, "living room": NEST, "empty": ""}})
    assert home.music_players == {"voice-pe": VPE, "living room": NEST}
    assert _home_config({}).music_players == {}


def test_youtube_s_brackets_are_not_read_out(home_config, tmp_path, monkeypatch):
    search = dict(SEARCH, tracks=[{"name": "So What (Audio) [Official Audio]", "uri": "yt://t/1",
                                   "media_type": "track", "artists": [{"name": "Miles Davis"}]}])
    line = _run(monkeypatch, home_config, tmp_path, FakeMA(search=search), "some jazz")
    assert line == "Playing So What by Miles Davis, sir."
