"""Text-mode audio stand-ins (`jarvis/audio/text_io.py`) and the `text`
subcommand's wiring (`jarvis.app.build_text_orchestrator`) — the rig used to
drive the real pipeline (real NLU/registry/persona/skills) with scripted text
instead of a mic, for end-to-end scenario testing without audio hardware."""

from __future__ import annotations

import asyncio
import dataclasses
import shutil

import numpy as np
import pytest

from jarvis import app
from jarvis.audio.text_io import TextIO, TextTTS, TextWake
from jarvis.skills.builtin import search
from jarvis.skills.registry import Registry
from tests.knowledge_harness import with_knowledge_paths


def test_text_wake_always_triggers():
    wake = TextWake()
    wake.reset()
    assert wake.triggered(None) is True


def test_text_io_round_trips_a_line():
    io = TextIO(["search black holes"])
    audio = io.record_utterance(8.0, 1.0, 2.0)
    assert len(audio) > 0
    assert io.transcribe(audio) == "search black holes"
    # consumed — a second transcribe() with no new record_utterance is empty
    assert io.transcribe(audio) == ""


def test_text_io_exhaustion_calls_on_exhausted():
    calls = []
    io = TextIO(["only line"], on_exhausted=lambda: calls.append(True))
    io.record_utterance(8.0, 1.0, 2.0)  # consumes the only line
    audio = io.record_utterance(8.0, 1.0, 2.0)  # now exhausted
    assert len(audio) == 0
    assert calls == [True]


def test_text_io_empty_deque_reads_as_silence_without_lines():
    io = TextIO([])
    audio = io.record_utterance(8.0, 1.0, 2.0)
    assert len(audio) == 0


def test_text_tts_prints(capsys):
    TextTTS().say("hello, sir")
    assert "Jarvis: hello, sir" in capsys.readouterr().out


# -- full pipeline, real NLU/registry/persona, scripted text -------------------
#
# Known issue #22: these used to run on the checkout's own data/ (training
# the NLU there, appending to the interaction log, calling Wikipedia). On the
# owner's machine that data/ is the pod's /app/data. Now each test gets a tmp
# data dir with a model trained once per module, and `search` is faked.



@pytest.fixture(scope="module")
def trained_models(tmp_path_factory, config, embedder):
    scratch = tmp_path_factory.mktemp("text_io_nlu")
    app.rebuild_nlu(dataclasses.replace(config, data_dir=scratch), Registry.discover(config))
    return scratch / "models"


@pytest.fixture
def cfg(config, tmp_path, trained_models):
    cfg = with_knowledge_paths(config, tmp_path)
    shutil.copytree(trained_models, cfg.data_dir / "models")
    return dataclasses.replace(
        cfg,
        reasoner=dataclasses.replace(cfg.reasoner, enabled=False),
        anthropic_api_key="blocked-for-this-test",
    )


@pytest.fixture
def no_wikipedia(monkeypatch):
    """Call the returned `apply()` AFTER `build_text_orchestrator`:
    `Registry.discover` reloads the skill modules, undoing an earlier patch."""
    asked: list[str] = []

    def title(_session, query):
        asked.append(query)
        return "Black hole"

    def apply():
        monkeypatch.setattr(search, "_search_title", title)
        monkeypatch.setattr(
            search, "_summary",
            lambda _s, _t: {"type": "standard", "extract": "A black hole is a region of spacetime."},
        )

    apply.asked = asked
    return apply


def test_build_text_orchestrator_runs_a_scripted_conversation(cfg, capsys, no_wikipedia):
    orch = app.build_text_orchestrator(cfg, lines=["search black holes", "shut down"])
    no_wikipedia()
    asyncio.run(orch.run())

    out = capsys.readouterr().out
    assert 'heard   : "search black holes"' in out
    assert "intent  : search" in out
    assert "Shutting down" in out or "Powering down" in out
    assert orch.running is False
    assert no_wikipedia.asked == ["black holes"], "search ran, against the fake"
    assert "A black hole is a region of spacetime." in out


def test_build_text_orchestrator_self_terminates_without_shutdown(cfg, no_wikipedia):
    orch = app.build_text_orchestrator(cfg, lines=["search cats"])
    no_wikipedia()
    # no "shut down" in the script — must still terminate via on_exhausted,
    # not hang forever re-waking (TextWake fires instantly every time)
    asyncio.run(asyncio.wait_for(orch.run(), timeout=15.0))
    assert orch.running is False


def test_the_full_pipeline_writes_only_to_its_own_data_dir(cfg, no_wikipedia, config):
    """#22: everything a conversation writes lands under the test's data dir."""
    before = {p for p in (config.data_dir / "interactions").rglob("*")} if (
        config.data_dir / "interactions").exists() else set()
    orch = app.build_text_orchestrator(cfg, lines=["search cats"])
    no_wikipedia()
    asyncio.run(asyncio.wait_for(orch.run(), timeout=15.0))
    after = {p for p in (config.data_dir / "interactions").rglob("*")} if (
        config.data_dir / "interactions").exists() else set()
    assert after == before
    assert any((cfg.data_dir / "interactions").rglob("*.jsonl"))
