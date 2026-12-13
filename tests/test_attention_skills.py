"""M9 stage 1: the three skills that let the owner ask and steer the attention
loop: "any security news?", "any alerts?", "be quiet for an hour".

They only use ``ctx.attention`` (skills import nothing from the core stack);
here it is a fake."""

from __future__ import annotations

from jarvis.core.context import Context
from jarvis.skills.builtin import alert_status, quiet_time, security_news


class FakeAttention:
    def __init__(self):
        self.quiet_for = None
        self.resumed = False

    def news_digest(self):
        return "Two stories today, sir."

    def alert_digest(self):
        return "No alerts are firing, sir."

    def quiet(self, minutes):
        self.quiet_for = minutes
        return f"Understood, sir. Quiet for {minutes} minutes."

    def resume(self):
        self.resumed = True
        return "Very good, sir."


def _ctx(config, tmp_path, attention=None):
    return Context(say=lambda _t: None, config=config, _data_dir=tmp_path, attention=attention)


def test_security_news_reads_the_digest(config, tmp_path):
    assert security_news.run(_ctx(config, tmp_path, FakeAttention())) == "Two stories today, sir."


def test_alert_status_reads_the_digest(config, tmp_path):
    assert alert_status.run(_ctx(config, tmp_path, FakeAttention())) == "No alerts are firing, sir."


def test_quiet_time_defaults_to_an_hour(config, tmp_path):
    att = FakeAttention()
    quiet_time.run(_ctx(config, tmp_path, att))
    assert att.quiet_for == 60


def test_quiet_time_takes_minutes_and_hours(config, tmp_path):
    att = FakeAttention()
    quiet_time.run(_ctx(config, tmp_path, att), duration="30 minutes")
    assert att.quiet_for == 30
    quiet_time.run(_ctx(config, tmp_path, att), duration="2 hours")
    assert att.quiet_for == 120


def test_you_can_talk_again(config, tmp_path):
    att = FakeAttention()
    quiet_time.run(_ctx(config, tmp_path, att), duration="resume")
    assert att.resumed


def test_without_the_attention_loop_they_say_so(config, tmp_path):
    for skill in (security_news, alert_status, quiet_time):
        line = skill.run(_ctx(config, tmp_path, None))
        assert "not" in line.lower() and line.endswith(".")
