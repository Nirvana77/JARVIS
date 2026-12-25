# Experiment: JARVIS and Edith learning from each other

Branch `jarvis-edith-mentor`, started 2026-12-25 at the owner's request: "I
would like both Jarvis and Edith to learn with one another so that they can
communicate and converse with one another to improve themselves. Keep this as
a separate branch and a separate thing." Merged into develop on 2026-12-25; then, at the owner's word ("Run them
nightly and have it do it live"), made nightly and live: see "Live" below.

## What it is

A conversation between the two, in a checkout with a *copy* of `data/`:

| who | does what | how |
|---|---|---|
| JARVIS | reports on himself: what he misunderstood, where he was corrected, what he confuses, how he takes each of those *now*, and his questions | `mentor digest` (from his interaction log) |
| Edith | asks how he takes a sentence, what a skill's examples are | `mentor ask`, `skills`, `examples` |
| Edith | teaches: a phrasing for a skill | `mentor teach "phrase => skill" --why …` |
| JARVIS | checks every lesson on a candidate model before taking it, and says why when he won't | `Mentee.try_lessons` |
| Edith | disputes a past turn of his that was a mistake (it stops counting as something he must keep) | `mentor dispute` |
| Edith | tells the owner what no lesson can fix | `mentor tell` |
| both | remember: the transcript, staged lessons, disputes, Edith's notes for next time | `data/mentor/` |

A session is one headless Claude Code run: `scripts/mentor-session`. Edith
may run only the mentor command and edit nothing (she can read the code).

## JARVIS's rules for a lesson

Refused without training when: a check by name or form takes the sentence
before the classifier; the skill does not exist; it is an example already
(or staged); he already understands it (≥ 0.7); it is nothing like the
skill's examples (cosine < 0.4 to the nearest one). Otherwise a candidate is
trained (the corpus embedded once, then only a new logistic-regression head)
and the lesson is accepted when the candidate takes it as the skill **and**
no probe a baseline gets right is lost. The baseline is the same corpus with
the lessons staged so far, retrained without the new ones. Probes: the seed
self-checks, recent sure direct turns (marked as "from use": they can be
mistakes, and can be disputed) and the first example of every label.

Accepted lessons are **staged** in `data/mentor/lessons.jsonl`, not applied:
the live corpus and model are never touched by this branch.

## How the first sessions went

**Session 1** (2026-12-25 ~01:00 UTC, $3 cap): Edith read the 14-day digest,
asked about every miss, found most already fixed by new builtins (pc,
music), taught two lessons (`repeat the news for me`, `can you repeat the
news` → security_news, both accepted, 0.21 → 0.68), had one refused as
already known, and told the owner what lessons cannot fix: arithmetic, "I'm
home", and the Edith/repeat phrases. She left five notes for herself.

What it showed, and what was changed for session 2:

- `ask` only showed the classifier, so phrases caught before it ("Repeat
  that", "Cancel Edith") looked broken. Now `ask` and the digest say so.
- After teaching, `ask` still used the live model, so a lesson's effect was
  invisible. Now it answers with the staged lessons too, and lessons build on
  each other.
- The digest listed misses fixed long since. Now each has a "now:" line.

Found while building it, before session 1:

- The gate first compared against the live model, which was trained on an
  older corpus: a retrain alone moved "Start the music." and the lesson got
  the blame. Now the baseline is a retrain of the same corpus.
- That probe was itself a mistake (it had run `open_app`): hence `dispute`.
- "what is 9 plus 10 => clock" was accepted (nothing was lost). Now a lesson
  unlike every example of its skill is refused (0.23 vs. ≥ 0.73 for good
  ones).
- Two lessons took 16 CPU-minutes (re-embedding the corpus per candidate);
  cached embeddings brought a `teach` to ~15 s, most of it loading the model.

**Session 2**: Edith started from her notes, skipped what was fixed or
caught, and found the first real fault in the live data by herself: learned
phrasings filed under `recall` that belong elsewhere ("What's on the news?",
"What the hell are you doing?", "What are these idiots doing?"). She
disputed "Start the music." when it blocked a news lesson, then taught the
lesson again, which is the loop the rejections are meant to drive, and wrote
it down as a rule for herself. Changed after it: a lesson that is an example
of *another* skill is named as such (it had read "one of my examples
already"), JARVIS flags his own odd learned phrasings in the digest, and
`mentor report` sums up every session for the owner.

**Session 3**: three lessons accepted, the conflicting `recall` example
named correctly, and a dispute of a learned phrasing that changed nothing
(it was no past turn). Changed after it: **unlearning** — Edith proposes,
JARVIS tries himself without the phrasing and stages its removal when
nothing is lost; once let go of, it can be taught under the right skill.
"Start the music." then blocked every unlearning too: the baseline decides it
by 0.002 (music 0.407 vs open_app 0.405), so probes decided by less than
0.05 no longer count.

**Session 4**: nothing left to teach; Edith let go of the two remaining
wrong `recall` phrasings (nothing lost) and skipped the two already gone.
She reported the template fillers in `recall` ("what do my notes say about
the weather in paris") as junk: they are deliberate (`PLACEHOLDER_FILLERS`,
M5), so `examples` now marks each example's source and the brief explains
templates. Her other reports stand: the progress check misses misheard forms
("How is clock code doing?", "Can I sell Edith? Progress."), the old name
Friday, and no skill for arithmetic or "I'm home".

## Where it stands

After four sessions: 7 lessons and 4 unlearnings staged, 3 past turns
disputed, about $12 of Claude in all. The digest's misses are all either
fixed, caught by a check, or covered by a staged lesson. What remains is for
the owner (`python -m jarvis mentor report` in this worktree).

How the two learn from each other, as it turned out:

- **Edith learns from JARVIS** through his reasons and her notes: by session
  2 she disputed a blocking past turn and retaught on her own; by session 4
  she checked what was already let go before asking again.
- **JARVIS learns from Edith** through lessons, disputes and unlearnings,
  each checked on a candidate before he takes it. His own answers improved
  each round because her sessions showed where they misled her.


## Open questions (for the owner)

- Apply staged lessons for real? They would become a fourth corpus source
  (like learned phrasings), with `learning undo`-style removal.
- Run sessions on a schedule (nightly, on the pod's log), or only on demand?
- Let Edith turn a `tell` into a Claude Code job (a new skill, a bug fix)
  that goes through the existing M12 bridge, with the owner's yes?
- JARVIS asking Edith in the moment ("I didn't understand X: what did they
  mean?") rather than in a nightly digest.

## Live (2026-12-25)

- **Nightly**: `services/mentor/jarvis-mentor.timer` → `scripts/mentor-nightly`
  in the main checkout, 01:30 UTC, $3 a session (`MENTOR_BUDGET`). Log:
  `data/mentor/runs/nightly-<time>.log`.
- **Applied, not just staged**: `mentor apply` checks every staged lesson and
  unlearning again, against the corpus as it is that night (it moves:
  phrasings learned from use, new skills), in the same gate as a session.
  Each is marked `applied` or `dropped` (with the reason) in
  `lessons.jsonl` / `unlearn.jsonl`. Applied lessons are the corpus's fourth
  source (`source="mentor"`); applied unlearnings leave a learned phrasing
  out (never a seed or a skill's own example). Both through
  `jarvis/mentor/live.py`, read by `app.training_corpus` and
  `Orchestrator._corpus`, so a runtime retrain keeps them.
- **Then**: if the corpus changed, `nlu rebuild` on the host (the model is in
  the shared `data/`, so the pod finds it current) and a pod restart.
- **Undo**: `mentor revoke "phrase"`, then `MENTOR_SESSION=0
  scripts/mentor-nightly`.

First apply, on a copy of the live data: all 4 unlearnings and 8 lessons went
through, nothing lost on 78 checks. Dry-run on the retrained model: "what's
on the news?" → security_news (was recall), "repeat the news for me" →
security_news 0.83, "is my PCM" → pc (which then asks for the PC by name:
the skill wants the word), "what time is it" and recall unchanged.
