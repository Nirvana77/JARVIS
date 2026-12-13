"""M9 stage 1: `[attention]` and `[home]`, and their two secrets from `.env`."""

from __future__ import annotations

from jarvis.config import load_config


def _write(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_off_unless_turned_on(tmp_path, monkeypatch):
    # the developer's own .env must not count: it may well hold HA_TOKEN
    monkeypatch.setattr("jarvis.config.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    monkeypatch.delenv("JARVIS_HOOK_TOKEN", raising=False)
    config = load_config(_write(tmp_path, ""))
    assert config.attention.enabled is False
    assert config.home.url == ""
    assert config.ha_token is None and config.hook_token is None


def test_the_settings_are_read(tmp_path):
    config = load_config(_write(tmp_path, """
[attention]
enabled = true
hooks_port = 9766
public_url = "http://192.168.0.10:30766/"
news_url = "http://192.168.0.101:30886"
max_hold_min = 20
max_interrupts_per_hour = 3
quiet_start = "22:30"
quiet_end = "06:45"

[home]
url = "http://192.168.1.169:8123/"
presence_entity = "sensor.phone_wifi"
ssid_prefix = "Home"
media_players = ["media_player.tv", "media_player.nest"]
speaker = "media_player.nest"
announce_volume = 70
"""))
    a, h = config.attention, config.home
    assert a.enabled and a.hooks_port == 9766 and a.max_hold_min == 20
    assert a.public_url == "http://192.168.0.10:30766"            # no trailing slash
    assert a.quiet_start == "22:30" and a.quiet_end == "06:45"
    assert h.url == "http://192.168.1.169:8123" and h.ssid_prefix == "Home"
    assert h.media_players == ("media_player.tv", "media_player.nest")
    assert h.announce_volume == 70


def test_nonsense_is_clamped_not_fatal(tmp_path):
    config = load_config(_write(tmp_path, """
[attention]
max_hold_min = -5
max_interrupts_per_hour = -1
quiet_start = "late"
[home]
announce_volume = 500
away_grace_s = -3
"""))
    assert config.attention.max_hold_min >= 1
    assert config.attention.max_interrupts_per_hour >= 0
    assert config.attention.quiet_start == "23:00"
    assert config.home.announce_volume == 100
    assert config.home.away_grace_s == 0


def test_the_secrets_come_from_the_environment_only(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_TOKEN", "ha-secret")
    monkeypatch.setenv("JARVIS_HOOK_TOKEN", "hook-secret")
    config = load_config(_write(tmp_path, ""))
    assert config.ha_token == "ha-secret" and config.hook_token == "hook-secret"
    assert "ha-secret" not in repr(config) and "hook-secret" not in repr(config)


def test_the_priority_is_the_dev_brain_over_the_pod(tmp_path, monkeypatch):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    assert load_config(_write(tmp_path, "")).attention.lease_priority == 1
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.43.0.1")
    assert load_config(_write(tmp_path, "")).attention.lease_priority == 0


def test_build_attention_is_nothing_when_off(tmp_path):
    from dataclasses import replace

    from jarvis.attention import build_attention

    config = replace(load_config(_write(tmp_path, "")), data_dir=tmp_path)
    assert build_attention(config) == (None, None)


def test_build_attention_wires_what_is_configured(tmp_path, monkeypatch):
    from dataclasses import replace

    from jarvis.attention import build_attention

    monkeypatch.setenv("HA_TOKEN", "t")
    monkeypatch.setenv("JARVIS_HOOK_TOKEN", "h")
    config = replace(load_config(_write(tmp_path, """
[attention]
enabled = true
hooks_port = 0
news_url = "http://cybernews:30886"
public_url = "http://brain:30766"
[home]
url = "http://ha:8123"
speaker = "media_player.nest"
""")), data_dir=tmp_path)
    attention, hooks = build_attention(config)
    assert attention.home is not None and attention.feed is not None
    assert attention.speaker.can_speak is False          # no voder handed in
    assert hooks.token == "h"
    assert attention.store.path == tmp_path / "attention" / "state.json"


def test_without_the_ha_token_nobody_is_home(tmp_path, monkeypatch):
    from dataclasses import replace

    from jarvis.attention import build_attention

    monkeypatch.setattr("jarvis.config.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    config = replace(load_config(_write(tmp_path, '[attention]\nenabled = true\n[home]\nurl = "http://ha:8123"\n')),
                     data_dir=tmp_path)
    attention, _ = build_attention(config)
    assert attention.home is None
