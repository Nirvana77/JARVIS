"""The experimental JARVIS <-> Edith mentoring (branch jarvis-edith-mentor):
JARVIS's report on himself, his answers to Edith, the lessons he accepts or
rejects (and why), and what both keep. Nothing here touches the repo's data/
or the live model: tmp directories, and candidates trained in tmp."""

from __future__ import annotations

import dataclasses
import datetime as _dt
import io
import json
from pathlib import Path

import pytest

from jarvis.mentor import cli
from jarvis.mentor.digest import build_digest
from jarvis.mentor.exchange import Exchange
from jarvis.mentor.mentee import Lesson, Mentee, parse_lesson, probes_from
from jarvis.nlu.classifier import Classifier, Prediction
from jarvis.nlu.corpus import Example
from jarvis.nlu.train import train

NOW = _dt.datetime(2026, 12, 25, 12, 0, 0)


def rec(heard, path="direct", label="clock", conf=0.9, runner=None, outcome="ok", said="", days_ago=0, **kw):
    ts = (NOW - _dt.timedelta(days=days_ago)).isoformat(timespec="seconds")
    r = {"heard": heard, "path": path, "label": label, "confidence": conf, "outcome": outcome,
         "said": said, "ts": ts, **kw}
    if runner:
        r["runner_up"] = list(runner)
    return r


# -- the digest -------------------------------------------------------------------

def test_the_digest_reports_what_went_wrong():
    records = [
        rec("what time is it", skill="clock"),
        rec("Turn off my PC.", path="build", label="unknown", conf=0.12, runner=("shutdown", 0.12),
            outcome="declined", said="I could not learn that earlier today, sir."),
        rec("turn off my pc", path="unknown", label="unknown", conf=0.1, said="I didn't catch that."),
        rec("What is 9 plus 10?", path="answer", label="unknown", conf=0.29, runner=("recall", 0.23),
            said="19."),
        rec("No.", path="correction", label="correction", conf=0.79),
        rec("flip a coin", label="flip_a_coin", conf=0.5, runner=("roll_a_die", 0.45), skill="flip_a_coin"),
        rec("ancient", path="unknown", label="unknown", days_ago=30),
    ]
    d = build_digest(records, now=NOW, days=7)
    assert d.turns == 6 and d.understood == 2
    top = d.unclear[0]
    assert top.times == 2 and top.declined and "pc" in top.heard.lower()
    assert all(u.heard != "ancient" for u in d.unclear)
    assert [c["heard"] for c in d.corrections] == ["No."]
    assert d.confusions == [("flip_a_coin", "roll_a_die", 1)]
    text = d.as_text()
    assert "x2" in text and "My questions for you" in text
    assert any("Which skill was meant" in q for q in d.questions())
    assert any("flip_a_coin against roll_a_die" in q for q in d.questions())


def test_an_empty_log():
    d = build_digest([], now=NOW)
    assert d.turns == 0 and d.questions() == []
    assert "0 turns" in d.as_text()


# -- the exchange ------------------------------------------------------------------

def test_the_exchange_keeps_the_conversation_and_what_was_learned(tmp_path):
    ex = Exchange(tmp_path / "mentor", clock=lambda: _dt.datetime(2026, 12, 25, 3, 0, tzinfo=_dt.timezone.utc))
    sid = ex.start()
    assert ex.current() == sid
    ex.say("edith", "ask", "how would you take 'kill the pc'?")
    ex.say("jarvis", "classify", "as shutdown", label="shutdown")
    assert [(t["who"], t["kind"]) for t in ex.turns()] == [("edith", "ask"), ("jarvis", "classify")]
    assert ex.turns()[1]["data"] == {"label": "shutdown"}
    ex.stage({"text": "kill the pc", "skill": "pc", "accepted": True})
    assert ex.staged()[0]["status"] == "staged" and ex.staged()[0]["session"] == sid
    assert ex.notes() == ""
    ex.remember("JARVIS rejects lessons that sound like shutdown.")
    assert "sound like shutdown" in ex.notes()
    assert ex.sessions() == [sid]


# -- the mentee, with fake models: the rules ------------------------------------------

class FakeClf:
    def __init__(self, table, default=("unknown", 0.1)):
        self.table = dict(table)
        self.default = default

    def predict(self, text):
        return self.table.get(text.lower(), self.default)

    def explain(self, text):
        label, conf = self.predict(text)
        return Prediction(label, conf, [(label, conf), ("other", 0.05)], 0.7)


CORPUS = [Example("what time is it", "clock", "skill"), Example("tell me the time", "clock", "skill"),
          Example("flip a coin", "flip_a_coin", "skill"), Example("turn off my pc", "pc", "skill")]


def fake_mentee(after: dict, before: dict | None = None):
    before = before or {"what time is it": ("clock", 0.95), "flip a coin": ("flip_a_coin", 0.9),
                        "turn off my pc": ("pc", 0.9), "shut the computer down": ("shutdown", 0.5)}
    trained = []

    def train_(examples, out):
        trained.append([e.text for e in examples if e.source == "mentor"])

    def load(_out):
        return FakeClf({**before, **after(trained[-1])} if callable(after) else {**before, **after})
    m = Mentee(FakeClf(before), CORPUS,
               [("what time is it", "clock"), ("flip a coin", "flip_a_coin"), ("turn off my pc", "pc")],
               train=train_, load=load)
    m.trained = trained
    return m


def test_a_good_lesson_is_accepted():
    m = fake_mentee({"shut the computer down": ("pc", 0.8)})
    v, = m.try_lessons([Lesson("shut the computer down", "pc")])
    assert v.accepted and v.before == ("shutdown", 0.5) and v.after == ("pc", 0.8)
    assert "nothing lost on 3 checks" in v.reason
    assert sorted(m.trained) == [[], ["shut the computer down"]]  # the baseline, and the candidate


def test_unknown_skill_known_example_and_understood_are_refused_without_training():
    m = fake_mentee({})
    vs = m.try_lessons([Lesson("x y", "nope"), Lesson("Turn off my PC.", "pc"), Lesson("what time is it?", "clock")])
    assert [v.accepted for v in vs] == [False, False, False]
    assert "no skill called 'nope'" in vs[0].reason
    assert "examples already" in vs[1].reason
    assert m.trained == []


def test_a_lesson_still_not_understood_is_refused_with_advice():
    m = fake_mentee({"shut the computer down": ("shutdown", 0.6)})
    v, = m.try_lessons([Lesson("shut the computer down", "pc")])
    assert not v.accepted and "Even taught it" in v.reason and "shutdown" in v.reason


def test_a_lesson_that_costs_what_he_knows_is_refused_and_named():
    def after(lessons):
        out = {"shut the computer down": ("pc", 0.8)}
        if "kill it" in lessons:
            out["flip a coin"] = ("pc", 0.6)  # the bad lesson breaks a probe
            out["kill it"] = ("pc", 0.7)
        return out
    m = fake_mentee(after)
    good, bad = m.try_lessons([Lesson("shut the computer down", "pc"), Lesson("kill it", "pc")])
    assert good.accepted, good.reason
    assert not bad.accepted and "'flip a coin' would become pc instead of flip_a_coin" in bad.reason
    assert bad.broke == [("flip a coin", "flip_a_coin", "pc")]


def test_too_many_lessons_at_once():
    with pytest.raises(ValueError):
        fake_mentee({}).try_lessons([Lesson(f"t {i}", "pc") for i in range(6)])


@pytest.mark.parametrize("arg,want", [("turn my computer off => pc", ("turn my computer off", "pc")),
                                      ("a => b => pc", ("a => b", "pc"))])
def test_parse_lesson(arg, want):
    l = parse_lesson(arg)
    assert (l.text, l.skill) == want


@pytest.mark.parametrize("arg", ["no arrow", "=> pc", "text =>"])
def test_parse_lesson_refuses(arg):
    with pytest.raises(ValueError):
        parse_lesson(arg)


def test_probes():
    records = [rec("what's the time", skill="clock", conf=0.9), rec("maybe", skill="clock", conf=0.3),
               rec("err", path="unknown", label="unknown")]
    probes = probes_from(CORPUS, records, seed=(("open github", "open_app"),))
    assert probes[0] == ("open github", "open_app")
    assert ("what's the time", "clock") in probes and ("maybe", "clock") not in probes
    assert {l for _, l in probes} >= {"clock", "flip_a_coin", "pc"}


# -- the mentee with a real model -----------------------------------------------------

REAL = [Example(t, "flip_a_coin", "skill") for t in ("flip a coin", "toss a coin", "heads or tails",
                                                      "flip a coin for me")] + \
       [Example(t, "roll_a_die", "skill") for t in ("roll a die", "throw a die", "roll the dice",
                                                     "roll a six sided die")] + \
       [Example(t, "clock", "skill") for t in ("what time is it", "tell me the time",
                                                "what's the time", "current time please")]


def test_with_a_real_model_a_lesson_is_tried_on_a_candidate_only(tmp_path, embedding_model, embedder):
    live = tmp_path / "live"
    train(REAL, embedding_model, live)
    load = lambda d: Classifier.load(d, embedding_model, threshold=0.35)  # noqa: E731
    m = Mentee(load(live), REAL, probes_from(REAL, []),
               train=lambda ex, out: train(ex, embedding_model, out), load=load)
    v, = m.try_lessons([Lesson("give me a random yes or no", "flip_a_coin")])
    assert v.after[0] == "flip_a_coin", v.reason
    assert v.accepted, v.reason
    assert sorted(p.name for p in live.iterdir()) == ["v1"]  # the live model is untouched


# -- the CLI --------------------------------------------------------------------------

@pytest.fixture
def tmp_config(config, tmp_path):
    return dataclasses.replace(config, data_dir=tmp_path / "data")


def _run(cfg, op, *args, mentee=None, **kw):
    out = io.StringIO()
    code = cli.run(cfg, op, list(args), mentee_factory=lambda _c: mentee, out=out, now=NOW, **kw)
    return code, out.getvalue()


def test_cli_a_session(tmp_config):
    interactions = tmp_config.interactions_dir / "voice-pe"
    interactions.mkdir(parents=True)
    (interactions / "2026-12-24.jsonl").write_text(json.dumps(
        rec("Turn off my PC.", path="build", label="unknown", conf=0.12, outcome="declined", device="voice-pe",
            days_ago=1)) + "\n")
    m = fake_mentee({"shut the computer down": ("pc", 0.8)})
    code, text = _run(tmp_config, "start")
    assert code == 0 and text.startswith("session ")
    code, text = _run(tmp_config, "digest", mentee=m)
    assert "Turn off my PC." in text and "My questions for you" in text
    code, text = _run(tmp_config, "ask", "shut", "the", "computer", "down", mentee=m)
    assert "as shutdown (0.50" in text
    code, text = _run(tmp_config, "teach", "shut the computer down => pc", "kill it => nope", mentee=m,
                      why="the owner says computer")
    assert "ACCEPTED 'shut the computer down' => pc" in text and "REJECTED 'kill it' => nope" in text
    code, text = _run(tmp_config, "tell", "the", "pc", "skill", "needs", "more", "examples")
    _run(tmp_config, "remember", "JARVIS", "takes", "computer", "as", "shutdown")
    _, notes = _run(tmp_config, "notes")
    assert "computer as shutdown" in notes
    _, start2 = _run(tmp_config, "start")
    assert "What you noted about JARVIS before" in start2
    ex = Exchange(cli.mentor_dir(tmp_config))
    first = ex.sessions()[0]
    kinds = [(t["who"], t["kind"]) for t in ex.turns(first)]
    assert kinds == [("edith", "ask"), ("jarvis", "digest"), ("edith", "ask"), ("jarvis", "classify"),
                     ("edith", "lesson"), ("jarvis", "accepted"), ("edith", "lesson"), ("jarvis", "rejected"),
                     ("edith", "for-owner")]
    assert [l["text"] for l in ex.staged()] == ["shut the computer down"]
    assert ex.turns(first)[4]["data"]["why"] == "the owner says computer"
    _, log = _run(tmp_config, "log", session=first)
    assert "[jarvis/accepted]" in log
    _, lessons = _run(tmp_config, "lessons")
    assert "shut the computer down" in lessons


def test_cli_a_bad_lesson_is_an_error_not_a_crash(tmp_config):
    code, text = _run(tmp_config, "teach", "no arrow here", mentee=fake_mentee({}))
    assert code == 2 and "phrase => skill" in text


def test_cli_never_writes_outside_its_dir(tmp_config):
    _run(tmp_config, "start")
    _run(tmp_config, "teach", "shut the computer down => pc", mentee=fake_mentee({"shut the computer down": ("pc", 0.8)}))
    written = sorted(str(p.relative_to(tmp_config.data_dir)) for p in Path(tmp_config.data_dir).rglob("*") if p.is_file())
    assert all(w.startswith("mentor/") for w in written), written


def test_what_a_retrain_moves_by_itself_is_not_the_lesson_s_fault():
    """The first trial: 'Start the music.' had run open_app once, a retrain
    alone made it music, and the lesson got the blame."""
    def after(lessons):
        out = {"flip a coin": ("pc", 0.6)}  # moved by any retrain, lesson or not
        if lessons:
            out["shut the computer down"] = ("pc", 0.8)
        return out
    m = fake_mentee(after)
    v, = m.try_lessons([Lesson("shut the computer down", "pc")])
    assert v.accepted, v.reason


def test_a_probe_from_use_is_named_so_it_can_be_disputed():
    def after(lessons):
        out = {"shut the computer down": ("pc", 0.8)}
        if lessons:
            out["what time is it"] = ("pc", 0.6)
        return out
    m = fake_mentee(after)
    m.from_use = {"what time is it"}
    v, = m.try_lessons([Lesson("shut the computer down", "pc")])
    assert not v.accepted and "a turn of mine from use" in v.reason


def test_a_disputed_past_turn_stops_blocking_lessons(tmp_config):
    def after(lessons):
        out = {"shut the computer down": ("pc", 0.8)}
        if lessons:
            out["what time is it"] = ("pc", 0.6)
        return out
    m = fake_mentee(after)
    assert "I no longer protect it" in m.dispute("What time is it?", "none")
    v, = m.try_lessons([Lesson("shut the computer down", "pc")])
    assert v.accepted, v.reason
    assert "is flip_a_coin" in m.dispute("toss it", "flip_a_coin")
    assert ("toss it", "flip_a_coin") in m.probes
    with pytest.raises(ValueError):
        m.dispute("x", "nope")


def test_cli_dispute_is_kept_and_applied_later(tmp_config):
    m = fake_mentee({})
    code, text = _run(tmp_config, "dispute", "Start the music. => none", mentee=m, why="it was music")
    assert code == 0 and ("no longer protect" in text.lower() or "wasn't holding" in text)
    ex = Exchange(cli.mentor_dir(tmp_config))
    assert ex.disputes()[0]["text"] == "Start the music." and ex.disputes()[0]["why"] == "it was music"
    assert [t["kind"] for t in ex.turns()][-2:] == ["dispute", "conceded"]


def test_a_lesson_nothing_like_its_skill_is_refused():
    m = fake_mentee({"what is 9 plus 10": ("clock", 0.6)})
    m._nearest = lambda text, examples: (0.23, examples[0]) if "plus" in text else (0.9, examples[0])
    v, = m.try_lessons([Lesson("what is 9 plus 10", "clock")])
    assert not v.accepted and "nothing like what clock does" in v.reason and "tell the owner" in v.reason
    assert m.trained == []


# -- the second round (after the first trial) ------------------------------------------

def test_a_sentence_caught_before_the_classifier_is_said_so_and_not_taught():
    m = fake_mentee({"repeat that": ("silence_that", 0.6)})
    m._caught = lambda t: "the repeat check" if "repeat" in t.lower() else None
    assert m.answer("Repeat that.")["caught"] == "the repeat check"
    v, = m.try_lessons([Lesson("repeat that", "pc")])
    assert not v.accepted and "never reaches my classifier" in v.reason
    assert m.trained == []


def test_staged_lessons_are_part_of_every_candidate_and_of_what_is_known():
    m = fake_mentee({"shut the computer down": ("pc", 0.8), "power off the box": ("pc", 0.7)})
    m.staged = [Lesson("shut the computer down", "pc")]
    vs = m.try_lessons([Lesson("Shut the computer down", "pc"), Lesson("power off the box", "pc")])
    assert "examples already" in vs[0].reason
    assert vs[1].accepted
    assert all("shut the computer down" in t for t in m.trained)


def test_ask_answers_now_and_with_the_staged_lessons():
    m = fake_mentee({"shut the computer down": ("pc", 0.8)})
    assert "taught" not in m.answer("shut the computer down")
    m.staged = [Lesson("shut the computer down", "pc")]
    got = m.answer("shut the computer down")
    assert got["now"]["label"] == "shutdown" and got["taught"]["label"] == "pc"


def test_cli_ask_and_digest_say_how_it_is_today(tmp_config):
    interactions = tmp_config.interactions_dir / "voice-pe"
    interactions.mkdir(parents=True)
    (interactions / "2026-12-24.jsonl").write_text("\n".join(json.dumps(r) for r in (
        rec("Repeat that.", path="answer", label="remember", conf=0.4, days_ago=1),
        rec("shut the computer down", path="unknown", label="unknown", conf=0.2, days_ago=1),
    )) + "\n")
    m = fake_mentee({"shut the computer down": ("pc", 0.8)})
    m._caught = lambda t: "the repeat check" if "repeat" in t.lower() else None
    m.staged = [Lesson("shut the computer down", "pc")]
    _, digest = _run(tmp_config, "digest", mentee=m)
    assert "now: caught by the repeat check" in digest
    assert "now: shutdown 0.50, with staged lessons: pc 0.80" in digest
    _, asked = _run(tmp_config, "ask", "Repeat that.", mentee=m)
    assert "never reaches my classifier" in asked
    _, asked = _run(tmp_config, "ask", "shut the computer down", mentee=m)
    assert "With the 1 lesson(s) staged so far: pc (0.80)" in asked


def test_the_real_catchers(config):
    caught = cli.catcher(config)  # Edith whatever the config calls her
    assert caught("Repeat that.") == "the repeat check"
    assert caught("Cancel Edith.") == "the cancel-Edith check"
    assert caught("How is Edith getting on?") == "the how-is-Edith-doing check"
    assert caught("Tell Edith to use the button") == "the talk-to-Edith check"
    assert caught("learn how to juggle") == "the learn-how-to check"
    assert caught("turn off my pc") is None


def test_an_example_of_another_skill_is_named_as_such():
    m = fake_mentee({})
    v, = m.try_lessons([Lesson("flip a coin", "pc")])
    assert not v.accepted and "but of flip_a_coin, not pc" in v.reason and "tell the owner" in v.reason
    v, = m.try_lessons([Lesson("flip a coin", "flip_a_coin")])
    assert "one of my flip_a_coin examples already" in v.reason


def test_he_finds_his_own_odd_learned_phrasings():
    corpus = [Example("what do my notes say", "recall", "skill"), Example("where did i park", "recall", "skill"),
              Example("what's on the news?", "recall", "learned"), Example("what did i note", "recall", "learned")]
    m = Mentee(FakeClf({}), corpus, [], make=lambda ex: FakeClf({}),
               nearest=lambda t, ex: (0.2, ex[0]) if "news" in t else (0.8, ex[0]))
    assert m.suspects() == [("what's on the news?", "recall", 0.2, "what do my notes say")]
    d = build_digest([], now=NOW)
    d.suspects = m.suspects()
    assert "look like nothing else of their skill" in d.as_text()
    assert any("Was that a mistake?" in q for q in d.questions())


def test_the_report_for_the_owner(tmp_config):
    m = fake_mentee({"shut the computer down": ("pc", 0.8)})
    _run(tmp_config, "start")
    _run(tmp_config, "teach", "shut the computer down => pc", mentee=m)
    _run(tmp_config, "dispute", "Start the music. => clock", mentee=m, why="open_app was wrong")
    _run(tmp_config, "tell", "recall has polluted phrasings")
    _run(tmp_config, "remember", "dispute first, then teach")
    _, text = _run(tmp_config, "report")
    for must in ("1 session(s), 1 lesson(s) staged, 0 learned phrasing(s) to drop, 1 past turn(s) disputed", "'shut the computer down' => pc",
                 "'Start the music.' is clock (open_app was wrong)", "recall has polluted phrasings",
                 "1 accepted, 0 rejected, 1 disputed", "dispute first, then teach"):
        assert must in text, must


# -- unlearning (after session 3) ---------------------------------------------------------

LEARNED_CORPUS = CORPUS + [Example("what does edith keep doing", "clock", "learned")]


def unlearn_mentee(after):
    trained = []

    def load(_o):
        return FakeClf({"what time is it": ("clock", 0.95), "flip a coin": ("flip_a_coin", 0.9),
                        "turn off my pc": ("pc", 0.9), **after(trained[-1])})
    m = Mentee(FakeClf({"what time is it": ("clock", 0.95), "flip a coin": ("flip_a_coin", 0.9),
                        "turn off my pc": ("pc", 0.9), "what does edith keep doing": ("clock", 0.6)}),
               LEARNED_CORPUS, [("what time is it", "clock"), ("flip a coin", "flip_a_coin")],
               train=lambda ex, out: trained.append([e.text for e in ex]), load=load)
    m.trained = trained
    return m


def test_a_wrong_learned_phrasing_is_let_go():
    def after(corpus):
        gone = "what does edith keep doing" not in corpus
        return {"what does edith keep doing": ("unknown", 0.2) if gone else ("clock", 0.6)}
    m = unlearn_mentee(after)
    v = m.try_unlearn("what does edith keep doing", why="it asks about Edith")  # the fake matches exactly
    assert v.accepted, v.reason
    assert v.before == ("clock", 0.6) and v.after == ("unknown", 0.2)
    assert m.unlearned == set()  # only staged: the CLI keeps it


def test_letting_go_that_costs_something_is_refused():
    def after(corpus):
        return {"what time is it": ("unknown", 0.3)} if "what does edith keep doing" not in corpus else {}
    v = unlearn_mentee(after).try_unlearn("what does edith keep doing")
    assert not v.accepted and "would cost me" in v.reason


def test_only_what_was_learned_from_use_can_go():
    m = unlearn_mentee(lambda c: {})
    assert "not one of my examples" in m.try_unlearn("never heard of it").reason
    v = m.try_unlearn("flip a coin")
    assert not v.accepted and "owner's own code" in v.reason


def test_cli_unlearn_is_staged_left_out_of_later_candidates_and_reported(tmp_config):
    def after(corpus):
        return {"what does edith keep doing": ("unknown", 0.2)} if "what does edith keep doing" not in corpus else {}
    m = unlearn_mentee(after)
    _run(tmp_config, "start")
    code, text = _run(tmp_config, "unlearn", "what does edith keep doing", mentee=m, why="about Edith")
    assert code == 0 and text.startswith("LET GO")
    ex = Exchange(cli.mentor_dir(tmp_config))
    assert ex.unlearned()[0]["text"] == "what does edith keep doing"
    assert [t["kind"] for t in ex.turns()][-2:] == ["unlearn", "let-go"]
    m.unlearned = {"what does edith keep doing"}
    m.try_lessons([Lesson("shut the computer down", "pc")])
    assert all("what does edith keep doing" not in c for c in m.trained[-1:])
    _, report = _run(tmp_config, "report")
    assert "1 learned phrasing(s) to drop" in report and "under clock" in report


class EdgeClf(FakeClf):
    """'start the music' decided by a hair."""

    def explain(self, text):
        label, conf = self.predict(text)
        second = conf - 0.002 if text.lower() == "start the music" else 0.05
        return Prediction(label, conf, [(label, conf), ("open_app", second)], 0.7)


def test_a_probe_on_the_edge_does_not_block():
    before = {"what time is it": ("clock", 0.95), "start the music": ("music", 0.407)}
    trained = []

    def load(_o):
        t = trained[-1]
        flipped = {"start the music": ("open_app", 0.41)} if any("x" in s for s in t) else {}
        return EdgeClf({**before, "shut it x": ("pc", 0.8), **flipped})
    m = Mentee(EdgeClf(before), CORPUS, [("what time is it", "clock"), ("start the music", "music")],
               train=lambda ex, out: trained.append([e.text for e in ex if e.source == "mentor"]), load=load)
    v, = m.try_lessons([Lesson("shut it x", "pc")])
    assert v.accepted, v.reason
    assert m.on_edge() == ["start the music"]


def test_once_let_go_it_can_be_taught_as_the_right_skill():
    m = unlearn_mentee(lambda c: {"what does edith keep doing": ("pc", 0.8)})
    v, = m.try_lessons([Lesson("what does edith keep doing", "pc")])
    assert "but of clock" in v.reason
    m.unlearned = {"what does edith keep doing"}
    v, = m.try_lessons([Lesson("what does edith keep doing", "pc")])
    assert v.accepted, v.reason


def test_examples_say_where_they_came_from(tmp_config):
    m = unlearn_mentee(lambda c: {})
    m.staged = [Lesson("shut it down", "clock")]
    m.unlearned = {"what does edith keep doing"}
    assert m.sourced("clock") == [("skill", "what time is it"), ("skill", "tell me the time"),
                                  ("unlearned", "what does edith keep doing"), ("staged", "shut it down")]
    _, text = _run(tmp_config, "examples", "clock", mentee=m)
    assert "[unlearned] what does edith keep doing" in text and "[staged] shut it down" in text
