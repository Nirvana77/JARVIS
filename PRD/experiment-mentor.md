# Experiment: JARVIS and Edith learning from each other

Branch `jarvis-edith-mentor`, started 2026-12-25 at the owner's request: "I
would like both Jarvis and Edith to learn with one another so that they can
communicate and converse with one another to improve themselves. Keep this as
a separate branch and a separate thing." **Not for develop yet; neither brain
runs it.**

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

**Session 2**: see below.

## Open questions (for the owner)

- Apply staged lessons for real? They would become a fourth corpus source
  (like learned phrasings), with `learning undo`-style removal.
- Run sessions on a schedule (nightly, on the pod's log), or only on demand?
- Let Edith turn a `tell` into a Claude Code job (a new skill, a bug fix)
  that goes through the existing M12 bridge, with the owner's yes?
- JARVIS asking Edith in the moment ("I didn't understand X: what did they
  mean?") rather than in a nightly digest.
