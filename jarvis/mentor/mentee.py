"""JARVIS's side of the conversation: answering Edith's questions about how
he understands things, and checking the lessons she proposes before he will
take them.

A lesson is tried on a *candidate* classifier, trained in a temporary
directory with the lesson added to his corpus. It is accepted when the
candidate understands it and loses nothing a *baseline* gets right: the same
corpus retrained without the lesson. Not the live model: that one was
trained on an older corpus, so a retrain alone moves things, and the first
trial run (2026-12-25) blamed a lesson for exactly that. The probes are his
seed self-checks, his recent sure turns (which may themselves have been
mistakes, so they are named as such) and one example of every skill. The
live model is never touched.
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from jarvis.nlu.corpus import Example

#: lessons tried in one go
MAX_LESSONS = 5
#: already understood this surely: nothing to teach
SURE = 0.7
#: a lesson this unlike every example of its skill is not that skill: the
#: first trial accepted "what is 9 plus 10 => clock" (0.23 to the nearest
#: clock example); good lessons measured 0.73 and up
ALIKE = 0.4
#: a probe the baseline itself decides by less than this is on the edge: any
#: change tips it, so it cannot count against a lesson. Measured 2026-12-25:
#: "Start the music." music 0.407 vs open_app 0.405 blocked every lesson and
#: every unlearning; the next-closest probe had a margin of 0.169
EDGE = 0.05


@dataclass(frozen=True)
class Lesson:
    text: str
    skill: str
    why: str = ""


@dataclass
class Verdict:
    lesson: Lesson
    accepted: bool
    reason: str
    before: tuple[str, float] = ("", 0.0)
    after: tuple[str, float] = ("", 0.0)
    broke: list[tuple[str, str, str]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"text": self.lesson.text, "skill": self.lesson.skill, "why": self.lesson.why,
                "accepted": self.accepted, "reason": self.reason,
                "before": list(self.before), "after": list(self.after),
                "broke": [list(b) for b in self.broke]}


def parse_lesson(arg: str, why: str = "") -> Lesson:
    """``"turn my computer off => pc"``."""
    if "=>" not in arg:
        raise ValueError(f"a lesson is 'phrase => skill', not {arg!r}")
    text, skill = (p.strip() for p in arg.rsplit("=>", 1))
    if not text or not skill:
        raise ValueError(f"a lesson is 'phrase => skill', not {arg!r}")
    return Lesson(text, skill, why)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower().rstrip(".!?"))


class Mentee:
    """``classifier``: the live one (read only). ``corpus``: what it was
    trained on. ``train``/``load``: how a candidate is made from a corpus,
    injected so tests can make it cheap."""

    def __init__(
        self,
        classifier,
        corpus: list[Example],
        probes: list[tuple[str, str]],
        *,
        train: Callable[[list[Example], Path], None] | None = None,
        load: Callable[[Path], object] | None = None,
        make: Callable[[list[Example]], object] | None = None,
        descriptions: dict[str, str] | None = None,
        from_use: set[str] | None = None,
        nearest: Callable[[str, list[str]], tuple[float, str]] | None = None,
        caught: Callable[[str], str | None] | None = None,
        staged: list[Lesson] = (),
        unlearned: list[str] = (),
    ) -> None:
        self.classifier = classifier
        self.corpus = list(corpus)
        self.probes = list(probes)
        self._train = train
        self._load = load
        #: a candidate straight from a corpus, no files (the CLI's: cached embeddings)
        self._make = make
        self.descriptions = descriptions or {}
        self._base = None
        #: (text, examples) -> (cosine, the nearest example); None: not checked
        self._nearest = nearest
        #: text -> what catches it before the classifier ("repeat", ...), or None
        self._caught = caught or (lambda _t: None)
        #: lessons accepted before: part of every candidate, so lessons build up
        self.staged = list(staged)
        #: learned phrasings whose removal was accepted: left out of every candidate
        self.unlearned = {_norm(t) for t in unlearned}
        #: probes that are past turns (may have been mistakes), not examples
        self.from_use: set[str] = set(from_use or ())

    # -- answering --------------------------------------------------------------

    def classify(self, text: str, classifier=None) -> dict:
        p = (classifier or self.classifier).explain(text)
        return {"text": text, "label": p.label, "confidence": round(float(p.confidence), 3),
                "similarity": round(float(p.similarity), 3),
                "ranked": [[l, round(float(c), 3)] for l, c in p.ranking[:3]]}

    def caught(self, text: str) -> str | None:
        """What takes the sentence before the classifier sees it, if anything."""
        return self._caught(text)

    def taught(self):
        """The classifier with the staged lessons in it; None without any."""
        return self.baseline() if self.staged else None

    def answer(self, text: str) -> dict:
        """Everything about how he takes ``text``: caught first, the live
        model, and with the staged lessons."""
        out = {"caught": self.caught(text), "now": self.classify(text)}
        taught = self.taught()
        if taught is not None:
            out["taught"] = self.classify(text, taught)
        return out

    def skills(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self.corpus:
            counts[e.label] = counts.get(e.label, 0) + 1
        return dict(sorted(counts.items()))

    def examples(self, label: str) -> list[str]:
        return [e.text for e in self.corpus if e.label == label]

    def sourced(self, label: str) -> list[tuple[str, str]]:
        """(source, text): seed (intents.json, templates included), skill (its
        own MANIFEST), learned (from use), staged (a lesson), unlearned.
        Session 4: Edith took the deliberate template fillers for junk."""
        out = []
        for e in self.corpus:
            if e.label == label:
                out.append(("unlearned" if _norm(e.text) in self.unlearned else e.source, e.text))
        out += [("staged", l.text) for l in self.staged if l.skill == label]
        return out

    # -- learning -----------------------------------------------------------------

    def _candidate(self, lessons: list[Lesson]):
        extra = [Example(text=l.text, label=l.skill, source="mentor") for l in [*self.staged, *lessons]]
        corpus = [e for e in self.corpus if _norm(e.text) not in self.unlearned]
        if self._make is not None:
            return self._make(corpus + extra)
        with tempfile.TemporaryDirectory(prefix="jarvis-mentor-") as tmp:
            out = Path(tmp) / "model"
            self._train(corpus + extra, out)
            return self._load(out)

    def dispute(self, text: str, skill: str) -> str:
        """Edith says a past turn was JARVIS's mistake: it stops being a
        probe, or becomes one with the right skill."""
        before = len(self.probes)
        self.probes = [(t, l) for t, l in self.probes if _norm(t) != _norm(text)]
        if skill and skill != "none":
            if skill not in self.skills():
                raise ValueError(f"I have no skill called {skill!r}")
            self.probes.append((text, skill))
        self._base = None
        if before == len(self.probes) and (not skill or skill == "none"):
            return f"I wasn't holding on to {text!r}."
        return (f"Understood: {text!r} is {skill}, not what I did then." if skill and skill != "none"
                else f"Understood: {text!r} was my mistake; I no longer protect it.")

    def suspects(self, sources=("learned",)) -> list[tuple[str, str, float, str]]:
        """Examples (by default the phrasings learned from use) that look like
        nothing else of their skill: (text, label, cosine, nearest other).
        Session 2: Edith found "What's on the news?" under recall by hand."""
        if self._nearest is None:
            return []
        out = []
        for e in self.corpus:
            if e.source not in sources:
                continue
            others = [x.text for x in self.corpus if x.label == e.label and x.text != e.text]
            if not others:
                continue
            sim, near = self._nearest(e.text, others)
            if sim < ALIKE:
                out.append((e.text, e.label, sim, near))
        return sorted(out, key=lambda x: x[2])

    def try_unlearn(self, text: str, why: str = "") -> Verdict:
        """Edith says a phrasing JARVIS learned from use is wrong (session 3:
        "What does Edith keep doing?" under recall, which a dispute could not
        touch). Only phrasings learned from use can go: the seed and the
        skills' own examples are the owner's. Accepted when a candidate
        without it loses nothing the baseline gets right."""
        found = [e for e in self.corpus if _norm(e.text) == _norm(text)]
        lesson = Lesson(text, found[0].label if found else "", why)
        if not found:
            return Verdict(lesson, False, f"{text!r} is not one of my examples.")
        if _norm(text) in self.unlearned:
            return Verdict(lesson, False, "I have let go of that one already.")
        if any(e.source != "learned" for e in found):
            return Verdict(lesson, False, f"{text!r} is one of my {found[0].label} examples from the "
                           "owner's own code, not something I learned from use: tell the owner.")
        base = self.baseline()
        before = base.predict(text)
        self.unlearned.add(_norm(text))
        try:
            cand = self._candidate([])
            broke = [(t, w, g) for t, w, g in self._broke(cand) if _norm(t) != _norm(text)]
        finally:
            self.unlearned.discard(_norm(text))
        after = cand.predict(text)
        if broke:
            lost = "; ".join(f"{t!r} would become {g} instead of {w}{self._from_use(t)}" for t, w, g in broke[:3])
            return Verdict(lesson, False, f"Letting go of it would cost me: {lost}.", before, after, broke)
        return Verdict(lesson, True, f"Let go: {text!r} was {before[0]} {before[1]:.2f}, without it "
                       f"{after[0]} {after[1]:.2f}, nothing lost on {len(self.probes)} checks.", before, after)

    def baseline(self):
        """The corpus retrained with the lessons staged so far and none of
        the ones being tried (once): what he would know without them."""
        if self._base is None:
            self._base = self._candidate([])
        return self._base

    def _margin(self, classifier, text: str) -> float:
        explain = getattr(classifier, "explain", None)
        if explain is None:
            return 1.0
        ranking = explain(text).ranking
        return float(ranking[0][1] - ranking[1][1]) if len(ranking) > 1 else 1.0

    def on_edge(self) -> list[str]:
        """Probes the baseline gets right by a hair: not counted."""
        base = self.baseline()
        return [t for t, l in self.probes if base.predict(t)[0] == l and self._margin(base, t) < EDGE]

    def _broke(self, candidate) -> list[tuple[str, str, str]]:
        base = self.baseline()
        edge = set(self.on_edge())
        broke = []
        for text, label in self.probes:
            if text in edge:
                continue
            if base.predict(text)[0] == label:
                got = candidate.predict(text)[0]
                if got != label:
                    broke.append((text, label, got))
        return broke

    def _from_use(self, text: str) -> str:
        if text in self.from_use:
            return (" (that one is a turn of mine from use: if I got it wrong then, tell me so"
                    " and it stops counting)")
        return ""

    def try_lessons(self, lessons: list[Lesson]) -> list[Verdict]:
        if len(lessons) > MAX_LESSONS:
            raise ValueError(f"at most {MAX_LESSONS} lessons at a time")
        labels = set(self.skills())
        known = {_norm(e.text): e.label for e in self.corpus if _norm(e.text) not in self.unlearned}
        known.update({_norm(l.text): l.skill for l in self.staged})
        verdicts: dict[int, Verdict] = {}
        tryable: list[tuple[int, Lesson]] = []
        for i, lesson in enumerate(lessons):
            before = self.classifier.predict(lesson.text)
            if self.caught(lesson.text):
                verdicts[i] = Verdict(lesson, False,
                                      f"That never reaches my classifier: {self.caught(lesson.text)} "
                                      "takes it first.", before)
            elif lesson.skill not in labels:
                verdicts[i] = Verdict(lesson, False, f"I have no skill called {lesson.skill!r}.", before)
            elif _norm(lesson.text) in known and known[_norm(lesson.text)] != lesson.skill:
                # session 2: a learned phrasing under the wrong skill read as "known already"
                verdicts[i] = Verdict(
                    lesson, False,
                    f"That is one of my examples already, but of {known[_norm(lesson.text)]}, not "
                    f"{lesson.skill}. If that example is wrong, it has to be removed: tell the owner.",
                    before)
            elif _norm(lesson.text) in known:
                verdicts[i] = Verdict(lesson, False, f"That is one of my {lesson.skill} examples already.",
                                      before)
            elif before[0] == lesson.skill and before[1] >= SURE:
                verdicts[i] = Verdict(lesson, False,
                                      f"I already understand that as {lesson.skill} ({before[1]:.2f}).", before)
            elif self._nearest is not None and (near := self._nearest(
                    lesson.text, self.examples(lesson.skill)))[0] < ALIKE:
                verdicts[i] = Verdict(
                    lesson, False,
                    f"That is nothing like what {lesson.skill} does: my nearest example of it is "
                    f"{near[1]!r} ({near[0]:.2f}). If the owner means it, the skill itself has to "
                    "change: tell the owner, not me.", before)
            else:
                tryable.append((i, lesson))
        if tryable:
            together = self._candidate([l for _, l in tryable])
            broke_all = self._broke(together)
            for i, lesson in tryable:
                # with regressions, each lesson alone: whose fault was it?
                cand = self._candidate([lesson]) if broke_all and len(tryable) > 1 else together
                broke = self._broke(cand) if cand is not together else broke_all
                before = self.classifier.predict(lesson.text)
                after = cand.predict(lesson.text)
                if broke:
                    lost = "; ".join(f"{t!r} would become {g} instead of {w}{self._from_use(t)}"
                                     for t, w, g in broke[:3])
                    verdicts[i] = Verdict(lesson, False, f"It would cost me what I know: {lost}.",
                                          before, after, broke)
                elif after[0] != lesson.skill:
                    verdicts[i] = Verdict(
                        lesson, False,
                        f"Even taught it, I would hear it as {after[0]} ({after[1]:.2f}). It is too far "
                        f"from my other {lesson.skill} examples, or too close to {after[0]}: "
                        "give me a phrasing nearer how the owner actually talks.",
                        before, after)
                else:
                    verdicts[i] = Verdict(
                        lesson, True,
                        f"Learned: {before[0]} {before[1]:.2f} before, {after[0]} {after[1]:.2f} after, "
                        f"nothing lost on {len(self.probes)} checks.", before, after)
        return [verdicts[i] for i in range(len(lessons))]


def probes_from(corpus: list[Example], records: list[dict], seed: tuple = (), *,
                sure: float = 0.6, limit: int = 200) -> list[tuple[str, str]]:
    """What a lesson must not unlearn: the seed self-checks, JARVIS's recent
    sure, direct, successful turns, and the first example of every label."""
    probes, seen = list(seed), {t for t, _ in seed}
    for r in reversed(records):
        if len(probes) >= limit:
            break
        if (r.get("path") == "direct" and r.get("outcome") == "ok" and r.get("skill")
                and float(r.get("confidence") or 0) >= sure and r.get("heard") not in seen):
            probes.append((r["heard"], r["skill"]))
            seen.add(r["heard"])
    firsts: dict[str, str] = {}
    for e in corpus:
        firsts.setdefault(e.label, e.text)
    for label, text in firsts.items():
        if text not in seen:
            probes.append((text, label))
            seen.add(text)
    return probes
