"""The mentor, live: what Edith taught, checked again overnight, in the corpus.

The owner, 2026-12-25: "Run them nightly and have it do it live." A lesson
JARVIS accepted in a session is *staged*; ``mentor apply`` checks the staged
ones again against the corpus as it is that night and marks each applied or
dropped. Applied lessons are the corpus's fourth source (``source="mentor"``),
applied unlearnings take a learned phrasing out of it, and ``mentor revoke``
undoes either.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from jarvis.core.orchestrator import Orchestrator
from jarvis.learning import Learning
from jarvis.mentor.exchange import Exchange
from jarvis.mentor.live import MentorLayer
from jarvis.mentor.mentee import Lesson
from jarvis.nlu.corpus import build_corpus
from jarvis.skills.contract import SkillManifest

from tests.test_mentor import _run, fake_mentee, tmp_config  # noqa: F401 — the fixture

PC = SkillManifest(name="pc", description="the desktop PC", examples=["turn off my pc"])


def _write(directory, name, *entries):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text("".join(json.dumps(e) + "\n" for e in entries))


def test_the_corpus_takes_applied_lessons_and_drops_applied_unlearnings():
    corpus = build_corpus(
        manifests=[PC],
        learned=[("is my pc on", "pc"), ("What's on the news?", "pc")],
        mentor=[("power the box down", "pc"), ("anything", "no_such_skill")],
        unlearned={"what's on the news"},
    )
    by_text = {e.text: e.source for e in corpus}
    assert by_text["power the box down"] == "mentor"
    assert "anything" not in by_text  # a skill that is gone takes its lessons with it
    assert "What's on the news?" not in by_text
    assert by_text["is my pc on"] == "learned"
    # unlearning reaches only what was learned from use, never the owner's own examples
    assert "turn off my pc" in {e.text for e in build_corpus(manifests=[PC], unlearned={"turn off my pc"})}


def test_only_applied_entries_count(tmp_path):
    _write(tmp_path, "lessons.jsonl",
           {"text": "a", "skill": "pc", "status": "applied"},
           {"text": "b", "skill": "pc", "status": "staged"},
           {"text": "c", "skill": "pc", "status": "dropped"},
           {"text": "d", "skill": "pc", "status": "revoked"})
    _write(tmp_path, "unlearn.jsonl",
           {"text": "What's  On the news?", "skill": "recall", "status": "applied"},
           {"text": "e", "skill": "recall", "status": "staged"})
    layer = MentorLayer(tmp_path)
    assert layer.lessons() == [("a", "pc")]
    assert layer.unlearned() == {"what's on the news"}
    assert MentorLayer(None).lessons() == [] and MentorLayer(tmp_path / "none").unlearned() == set()


def test_the_learning_facade_carries_the_layer(tmp_config, config):  # noqa: F811
    assert Learning.from_config(tmp_config).mentor.dir == tmp_config.data_dir / "mentor"
    assert Learning.in_memory(config).mentor.lessons() == []


def test_every_retrain_corpus_has_the_layer(tmp_path):
    _write(tmp_path, "lessons.jsonl", {"text": "power the box down", "skill": "pc", "status": "applied"})
    learning = SimpleNamespace(phrasings=SimpleNamespace(examples=lambda: []), mentor=MentorLayer(tmp_path))
    corpus = Orchestrator._corpus(SimpleNamespace(learning=learning), [PC])
    assert ("power the box down", "mentor") in {(e.text, e.source) for e in corpus}


def test_set_status_rewrites_the_matching_entry(tmp_path):
    ex = Exchange(tmp_path)
    ex.stage({"text": "Power the box down", "skill": "pc", "reason": "Learned"}, sid="s")
    ex.stage({"text": "other", "skill": "pc", "reason": "Learned"}, sid="s")
    assert ex.set_status("lessons", "power the box  down", "applied", "rechecked") == 1
    got = {e["text"]: e for e in ex.staged()}
    assert got["Power the box down"]["status"] == "applied"
    assert got["Power the box down"]["status_reason"] == "rechecked"
    assert got["other"]["status"] == "staged"
    assert ex.set_status("lessons", "never", "applied") == 0


def test_apply_checks_again_and_marks_each(tmp_config):  # noqa: F811
    ex = Exchange(tmp_config.data_dir / "mentor")
    ex.stage({"text": "shut the computer down", "skill": "pc", "reason": "Learned"}, sid="s")
    ex.stage({"text": "what time is it", "skill": "pc", "reason": "Learned"}, sid="s")
    m = fake_mentee({"shut the computer down": ("pc", 0.8)})
    code, text = _run(tmp_config, "apply", mentee=m)
    assert code == 0
    status = {e["text"]: e["status"] for e in ex.staged()}
    assert status == {"shut the computer down": "applied", "what time is it": "dropped"}
    assert "corpus changed: yes" in text
    # what was applied is what later candidates already know
    assert MentorLayer(tmp_config.data_dir / "mentor").lessons() == [("shut the computer down", "pc")]
    _, again = _run(tmp_config, "apply", mentee=fake_mentee({}))
    assert "corpus changed: no" in again


def test_apply_starts_from_what_is_applied_not_from_what_is_staged(tmp_config):  # noqa: F811
    ex = Exchange(tmp_config.data_dir / "mentor")
    ex.stage({"text": "shut the computer down", "skill": "pc", "reason": "Learned"}, sid="s")
    m = fake_mentee({"shut the computer down": ("pc", 0.8)})
    m.staged = [Lesson("shut the computer down", "pc")]  # as build_mentee gives it for a session
    _run(tmp_config, "apply", mentee=m)
    assert ex.staged()[0]["status"] == "applied"  # not "already one of my examples"


def test_apply_unlearnings(tmp_config):  # noqa: F811
    ex = Exchange(tmp_config.data_dir / "mentor")
    ex.stage_unlearn({"text": "what does edith keep doing", "skill": "clock", "reason": "Let go"}, sid="s")
    from tests.test_mentor import unlearn_mentee

    m = unlearn_mentee(lambda c: {"what does edith keep doing": ("unknown", 0.2)}
                       if "what does edith keep doing" not in c else {})
    _, text = _run(tmp_config, "apply", mentee=m)
    assert ex.unlearned()[0]["status"] == "applied" and "corpus changed: yes" in text
    assert MentorLayer(tmp_config.data_dir / "mentor").unlearned() == {"what does edith keep doing"}


def test_revoke_undoes_a_lesson_or_an_unlearning(tmp_config):  # noqa: F811
    ex = Exchange(tmp_config.data_dir / "mentor")
    ex.stage({"text": "power the box down", "skill": "pc", "reason": "Learned"}, sid="s")
    ex.set_status("lessons", "power the box down", "applied")
    ex.stage_unlearn({"text": "what's on the news?", "skill": "recall", "reason": "Let go"}, sid="s")
    ex.set_status("unlearn", "what's on the news?", "applied")
    code, text = _run(tmp_config, "revoke", "Power the box down")
    assert code == 0 and "corpus changed: yes" in text
    _run(tmp_config, "revoke", "what's on the news?")
    layer = MentorLayer(tmp_config.data_dir / "mentor")
    assert layer.lessons() == [] and layer.unlearned() == set()
    code, text = _run(tmp_config, "revoke", "never taught")
    assert code == 2 and "nothing" in text.lower()


def test_report_shows_status(tmp_config):  # noqa: F811
    ex = Exchange(tmp_config.data_dir / "mentor")
    ex.stage({"text": "power the box down", "skill": "pc", "reason": "Learned"}, sid="s")
    ex.set_status("lessons", "power the box down", "applied", "rechecked")
    _, text = _run(tmp_config, "report")
    assert "[applied] 'power the box down' => pc" in text


def test_one_way_of_comparing_sentences_everywhere(tmp_path):
    from jarvis.mentor.live import norm
    from jarvis.mentor.mentee import _norm

    for a in ("What's on the news?", "  what's ON the   news ", "What's on the news."):
        assert norm(a) == _norm(a) == "what's on the news"
    corpus = build_corpus(manifests=[PC], learned=[("What's on the news?", "pc")],
                          unlearned={norm("what's on the news")})
    assert "What's on the news?" not in {e.text for e in corpus}


def test_a_phrasing_let_go_of_in_the_same_apply_can_then_be_taught(tmp_config):  # noqa: F811
    from tests.test_mentor import unlearn_mentee

    ex = Exchange(tmp_config.data_dir / "mentor")
    ex.stage_unlearn({"text": "What does Edith keep doing?", "skill": "clock", "reason": "Let go"}, sid="s")
    ex.stage({"text": "What does Edith keep doing?", "skill": "pc", "reason": "Learned"}, sid="s")
    m = unlearn_mentee(lambda c: {"what does edith keep doing": ("unknown", 0.2)}
                       if "what does edith keep doing" not in c else {})
    _, text = _run(tmp_config, "apply", mentee=m)
    assert ex.unlearned()[0]["status"] == "applied"
    assert "but of clock" not in text
