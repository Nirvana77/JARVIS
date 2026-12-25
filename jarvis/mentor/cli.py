"""``python -m jarvis mentor <op>``: Edith's way of talking with JARVIS.

    start                      a new session (prints its id)
    digest [--days N]          JARVIS's report on himself, and his questions
    ask "sentence"             how JARVIS would take it
    skills                     every skill he knows, with its example count
    examples SKILL             a skill's training examples
    teach "phrase => skill" [...] [--why TEXT]
                               lessons; JARVIS tries them on a candidate model
                               and accepts or rejects each, saying why
    tell "text"                something for JARVIS's owner (a code change
                               that would help, a bug): kept in the transcript
    unlearn "phrase" [--why TEXT]
                               a phrasing JARVIS learned from use that is
                               wrong: he tries himself without it, and lets
                               go of it (staged) if nothing is lost
    dispute "past turn => skill|none"
                               a turn JARVIS got wrong in use: no longer a
                               check a lesson must pass (or checked as skill)
    remember "text"            Edith's note to herself for the next session
    notes                      what she noted before
    log [--session ID]         the conversation so far
    lessons                    the lessons accepted and staged
    report                     for the owner: every session's outcome

Every op but ``log``, ``notes`` and ``lessons`` is a pair of turns in the
session's transcript: what Edith asked, what JARVIS answered.
"""

from __future__ import annotations

import datetime as _dt
import json
import sys

from jarvis.mentor.digest import build_digest
from jarvis.mentor.exchange import Exchange
from jarvis.mentor.mentee import Lesson, Mentee, parse_lesson, probes_from


def mentor_dir(config):
    return config.data_dir / "mentor"


def _records(config) -> list[dict]:
    from jarvis.learning.interactions import InteractionLog

    try:
        return InteractionLog(config.interactions_dir).records()
    except OSError:
        return []


def _failures(config) -> list[str]:
    path = config.learning_dir / "builtin-failures.jsonl"
    out = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            out.append(f"{d.get('skill', '?')}: {str(d.get('error', d.get('reason', '')))[:120]}")
    except OSError:
        pass
    return out


class CachedCandidates:  # pragma: no cover — the real embedder
    """Candidates without files or re-embedding: the corpus is embedded once
    (a full retrain took ~16 CPU-minutes for two lessons in the first trial),
    then each candidate is only a new logistic-regression head, as
    ``nlu.train.train`` fits it."""

    def __init__(self, classifier, nlu) -> None:
        self.clf = classifier
        self.nlu = nlu
        self._cache: dict[str, object] = {}

    def _embed(self, texts) -> None:
        import numpy as np

        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            for text, vec in zip(missing, self.clf._embedder.embed(missing)):
                self._cache[text] = np.asarray(vec, dtype=np.float32)

    def nearest(self, text: str, examples: list[str]) -> tuple[float, str]:
        import numpy as np

        if not examples:
            return 0.0, ""
        self._embed([text, *examples])
        sims = np.stack([self._cache[e] for e in examples]) @ self._cache[text]
        i = int(np.argmax(sims))
        return float(sims[i]), examples[i]

    def __call__(self, examples):
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        from jarvis.nlu.classifier import Classifier
        from jarvis.nlu.train import _LR_C

        self._embed([e.text for e in examples])
        X = np.stack([self._cache[e.text] for e in examples])
        y = np.array([e.label for e in examples])
        head = LogisticRegression(C=_LR_C, max_iter=1000).fit(X, y)
        return Classifier(self.clf._embedder, head, head.classes_.tolist(), self.nlu.threshold, 0,
                          self.nlu.embedding_model, train_embeddings=X,
                          similarity_floor=self.nlu.similarity_floor)


def catcher(config):
    """What the orchestrator takes before its classifier (by name or by form):
    "Repeat that" and "Cancel Edith" never reach it, so a classifier label for
    them means nothing (the first trial: Edith reported them as broken)."""
    from jarvis.core import orchestrator as o

    configured = (getattr(getattr(config, "claude_code", None), "name", "") or "Claude Code").strip()
    # the pod calls her Edith; a checkout without [claude_code] has the default
    names = list(dict.fromkeys([configured, "Edith"]))

    def caught(text: str) -> str | None:
        if o._repeat_asked(text):
            return "the repeat check"
        for name in names:
            if o._cancel_asked(text, name):
                return f"the cancel-{name} check"
            if o._progress_asked(text, name):
                return f"the how-is-{name}-doing check"
            if o._helper_asked(text, name) is not None:
                return f"the talk-to-{name} check"
        if o._learn_asked(text) is not None:
            return "the learn-how-to check"
        return None
    return caught


def staged_lessons(config) -> list:
    from jarvis.mentor.mentee import Lesson

    return [Lesson(l["text"], l["skill"], l.get("why", "")) for l in Exchange(mentor_dir(config)).staged()
            if l.get("status", "staged") in ("staged", "applied")]


def build_mentee(config) -> Mentee:  # pragma: no cover — loads the real model
    from jarvis.app import training_corpus
    from jarvis.core.orchestrator import _SELF_CHECK_SEED_PROBES
    from jarvis.nlu.classifier import Classifier
    from jarvis.nlu.train import train
    from jarvis.skills.registry import Registry

    registry = Registry.discover(config)
    # without the applied lessons and unlearnings: the mentee adds them itself
    corpus = training_corpus(config, registry, mentor=False)
    nlu = config.nlu
    load = lambda d: Classifier.load(d, nlu.embedding_model, threshold=nlu.threshold,  # noqa: E731
                                     similarity_floor=nlu.similarity_floor)
    classifier = load(config.nlu_model_dir)
    descriptions = {m.name: m.description for m in registry.manifests()}
    records = _records(config)
    mentee = Mentee(
        classifier, corpus, probes_from(corpus, records, _SELF_CHECK_SEED_PROBES),
        make=(cached := CachedCandidates(classifier, nlu)), nearest=cached.nearest,
        descriptions=descriptions,
        from_use={r["heard"] for r in records if r.get("heard")},
        caught=catcher(config), staged=staged_lessons(config),
        unlearned=[u["text"] for u in Exchange(mentor_dir(config)).unlearned()
                   if u.get("status", "staged") in ("staged", "applied")],
    )
    for d in Exchange(mentor_dir(config)).disputes():
        mentee.dispute(d["text"], d["skill"])
    return mentee


def report(ex: Exchange) -> str:
    """For the owner: what came of the sessions, in one page."""
    lines = ["# JARVIS and Edith: what came of it", ""]
    staged, disputes, unlearned = ex.staged(), ex.disputes(), ex.unlearned()
    lines.append(f"{len(ex.sessions())} session(s), {len(staged)} lesson(s) staged, "
                 f"{len(unlearned)} learned phrasing(s) to drop, {len(disputes)} past turn(s) disputed.")

    def tag(e):
        why = f" ({e['status_reason']})" if e.get("status_reason") else ""
        return f"[{e.get('status', 'staged')}]", why
    if staged:
        lines += ["", "## Lessons JARVIS accepted (applied: in his live corpus)"]
        lines += [f"- {tag(l)[0]} {l['text']!r} => {l['skill']}: {l['reason']}{tag(l)[1]}" for l in staged]
    if unlearned:
        lines += ["", "## Learned phrasings JARVIS agreed to drop (applied: out of his live corpus)"]
        lines += [f"- {tag(u)[0]} {u['text']!r} (under {u['skill']}): {u['reason']}{tag(u)[1]}"
                  for u in unlearned]
    if disputes:
        lines += ["", "## Past turns Edith showed were mistakes"]
        lines += [f"- {d['text']!r} is {d['skill']}" + (f" ({d['why']})" if d.get("why") else "")
                  for d in disputes]
    told = [(sid, t["text"]) for sid in ex.sessions() for t in ex.turns(sid) if t["kind"] == "for-owner"]
    if told:
        lines += ["", "## What Edith told you"]
        lines += [f"- ({sid[:8]}) {text}" for sid, text in told]
    for sid in ex.sessions():
        kinds = [t["kind"] for t in ex.turns(sid)]
        lines.append(f"\nSession {sid}: {kinds.count('accepted')} accepted, {kinds.count('rejected')} "
                     f"rejected, {kinds.count('dispute')} disputed, {kinds.count('ask')} questions asked.")
    notes = ex.notes()
    if notes:
        lines += ["", "## Edith's own notes about JARVIS", notes.rstrip()]
    return "\n".join(lines)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def apply_staged(ex: Exchange, mentee: Mentee) -> tuple[list[str], bool]:
    """The nightly step: every staged lesson and unlearning checked again,
    against the corpus as it is now (it changed since the session: phrasings
    learned from use, new skills) plus what is applied already. Each is marked
    applied or dropped; returns the lines to print and whether the live corpus
    changed."""
    from jarvis.mentor.live import norm
    from jarvis.mentor.mentee import MAX_LESSONS

    lessons, unlearnings = ex.staged(), ex.unlearned()
    mentee.staged = [Lesson(e["text"], e["skill"], e.get("why", "")) for e in lessons
                     if e.get("status") == "applied"]
    mentee.unlearned = {norm(e["text"]) for e in unlearnings if e.get("status") == "applied"}
    mentee._base = None
    out, changed = [], False

    def pending(entries):
        seen, todo = set(), []
        for e in entries:
            if e.get("status", "staged") == "staged" and norm(e["text"]) not in seen:
                seen.add(norm(e["text"]))
                todo.append(e)
        return todo

    for e in pending(unlearnings):
        v = mentee.try_unlearn(e["text"], e.get("why", ""))
        ex.set_status("unlearn", e["text"], "applied" if v.accepted else "dropped", v.reason)
        out.append(f"{'UNLEARNED' if v.accepted else 'KEPT'} {e['text']!r}: {v.reason}")
        if v.accepted:
            mentee.unlearned.add(norm(e["text"]))
            mentee._base = None
            changed = True
    todo = pending(lessons)
    for i in range(0, len(todo), MAX_LESSONS):
        batch = [Lesson(e["text"], e["skill"], e.get("why", "")) for e in todo[i:i + MAX_LESSONS]]
        for v in mentee.try_lessons(batch):
            ex.set_status("lessons", v.lesson.text, "applied" if v.accepted else "dropped", v.reason)
            out.append(f"{'APPLIED' if v.accepted else 'DROPPED'} {v.lesson.text!r} => {v.lesson.skill}: "
                       f"{v.reason}")
            if v.accepted:
                mentee.staged.append(v.lesson)
                changed = True
        mentee._base = None
    return out, changed


def _now_line(got: dict) -> str:
    if got.get("caught"):
        return f"now: caught by {got['caught']}"
    n = got["now"]
    line = f"now: {n['label']} {n['confidence']:.2f}"
    if got.get("taught"):
        line += f", with staged lessons: {got['taught']['label']} {got['taught']['confidence']:.2f}"
    return line


def run(config, op: str, args: list[str], *, days: int = 7, why: str = "", session: str | None = None,
        mentee_factory=build_mentee, out=None, now=None) -> int:
    out = out or sys.stdout
    ex = Exchange(mentor_dir(config))
    p = lambda s="": print(s, file=out)  # noqa: E731

    if op == "start":
        sid = ex.start()
        notes = ex.notes()
        p(f"session {sid}")
        if notes:
            p("\nWhat you noted about JARVIS before:\n" + notes)
        return 0
    if op == "log":
        for t in ex.turns(session):
            p(f"[{t['who']}/{t['kind']}] {t['text']}")
        return 0
    if op == "notes":
        p(ex.notes() or "(nothing noted yet)")
        return 0
    if op == "lessons":
        for l in ex.staged():
            p(f"{l['text']!r} => {l['skill']}  ({l['session']}) {l['reason']}")
        return 0
    if op == "report":
        p(report(ex))
        return 0
    if op == "revoke":
        text = " ".join(args).strip()
        was = [e.get("status") for e in ex.staged() + ex.unlearned()
               if text and _norm(e.get("text", "")) == _norm(text)]
        n = (ex.set_status("lessons", text, "revoked", "the owner") +
             ex.set_status("unlearn", text, "revoked", "the owner")) if text else 0
        if not n:
            p(f"Nothing taught or let go of as {text!r}.")
            return 2
        p(f"revoked {text!r} ({n} entr{'y' if n == 1 else 'ies'})")
        p(f"corpus changed: {'yes' if 'applied' in was else 'no'}")
        return 0
    if op == "remember":
        text = " ".join(args).strip()
        if not text:
            p("remember what?")
            return 2
        ex.remember(text)
        p("noted for next time")
        return 0
    if op == "tell":
        text = " ".join(args).strip()
        if not text:
            p("tell what?")
            return 2
        ex.say("edith", "for-owner", text, sid=session)
        p("kept for the owner")
        return 0
    if op == "digest":
        d = build_digest(_records(config), now=now or _dt.datetime.now(), days=days,
                         builtin_failures=_failures(config))
        try:
            mentee = mentee_factory(config)
        except Exception:  # noqa: BLE001 — no model: the report without "now"
            mentee = None
        if mentee is not None:
            for u in d.unclear:
                d.now[u.heard] = _now_line(mentee.answer(u.heard))
            d.suspects = mentee.suspects()
        text = d.as_text()
        ex.say("edith", "ask", f"How have you been doing, the last {days} days?", sid=session)
        ex.say("jarvis", "digest", text, sid=session, questions=d.questions())
        p(text)
        return 0

    mentee = mentee_factory(config)
    if op == "apply":
        lines, changed = apply_staged(ex, mentee)
        for line in lines or ["nothing staged"]:
            p(line)
        p(f"corpus changed: {'yes' if changed else 'no'}")
        return 0
    if op == "ask":
        text = " ".join(args).strip()
        got = mentee.answer(text)
        now_ = got["now"]
        ranked = ", ".join(f"{l} {c:.2f}" for l, c in now_["ranked"])
        answer = (f"I would take {text!r} as {now_['label']} ({now_['confidence']:.2f}, similarity "
                  f"{now_['similarity']:.2f}). Ranked: {ranked}.")
        if got.get("taught"):
            t = got["taught"]
            answer += (f" With the {len(mentee.staged)} lesson(s) staged so far: {t['label']} "
                       f"({t['confidence']:.2f}).")
        if got["caught"]:
            answer = (f"{text!r} never reaches my classifier: {got['caught']} takes it first, and "
                      f"that works today. (My classifier alone would say {now_['label']}.)")
        ex.say("edith", "ask", text, sid=session)
        ex.say("jarvis", "classify", answer, sid=session, **got)
        p(answer)
        return 0
    if op == "skills":
        skills = mentee.skills()
        lines = [f"{k} ({n}): {mentee.descriptions.get(k, '')}".rstrip(": ") for k, n in skills.items()]
        ex.say("edith", "ask", "What do you know?", sid=session)
        ex.say("jarvis", "skills", f"{len(skills)} skills and intents", sid=session)
        p("\n".join(lines))
        return 0
    if op == "examples":
        label = " ".join(args).strip()
        found = mentee.sourced(label)
        ex.say("edith", "ask", f"What are your examples of {label}?", sid=session)
        ex.say("jarvis", "examples", f"{len(found)} examples of {label}", sid=session,
               examples=[f"[{src}] {text}" for src, text in found])
        p("\n".join(f"[{src}] {text}" for src, text in found) if found else f"I have no examples of {label!r}.")
        return 0
    if op == "unlearn":
        text = " ".join(args).strip()
        if not text:
            p("unlearn what?")
            return 2
        v = mentee.try_unlearn(text, why)
        sid = session or ex.current()
        ex.say("edith", "unlearn", f"{text!r} is wrong: let go of it", sid=sid, why=why)
        ex.say("jarvis", "let-go" if v.accepted else "kept", v.reason, sid=sid, **v.as_dict())
        if v.accepted:
            ex.stage_unlearn(v.as_dict(), sid=sid)
        p(f"{'LET GO' if v.accepted else 'KEPT'} {text!r}: {v.reason}")
        return 0
    if op == "dispute":
        try:
            lesson = parse_lesson(" ".join(args), why)
            answer = mentee.dispute(lesson.text, lesson.skill)
        except ValueError as exc:
            p(str(exc))
            return 2
        ex.say("edith", "dispute", f"{lesson.text!r} was your mistake: it is {lesson.skill}",
               sid=session, why=why)
        ex.say("jarvis", "conceded", answer, sid=session)
        ex.add_dispute(lesson.text, lesson.skill, why)
        p(answer)
        return 0
    if op == "teach":
        try:
            lessons = [parse_lesson(a, why) for a in args]
            verdicts = mentee.try_lessons(lessons)
        except ValueError as exc:
            p(str(exc))
            return 2
        sid = session or ex.current()
        for v in verdicts:
            ex.say("edith", "lesson", f"{v.lesson.text!r} => {v.lesson.skill}", sid=sid, why=v.lesson.why)
            ex.say("jarvis", "accepted" if v.accepted else "rejected", v.reason, sid=sid, **v.as_dict())
            if v.accepted:
                ex.stage(v.as_dict(), sid=sid)
            p(f"{'ACCEPTED' if v.accepted else 'REJECTED'} {v.lesson.text!r} => {v.lesson.skill}: {v.reason}")
        return 0
    p(f"unknown op {op!r}")
    return 2
