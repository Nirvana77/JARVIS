"""JARVIS and Edith, learning from each other (experimental, branch
``jarvis-edith-mentor``; not on develop, not in either brain).

The idea, as the owner put it on 2026-12-25: "both JARVIS and Edith learn
with one another, so they can communicate and converse to improve
themselves". This package is the first, bounded form of that:

- **JARVIS reports on himself** (`digest`): what he failed to understand,
  was corrected on, refused, or confused, from his own interaction log —
  and the questions he would like answered about it.
- **Edith asks him** (`Mentee.classify` / `examples` / `skills`): how he
  would take a sentence, what a skill's examples are, what he knows.
- **Edith teaches, JARVIS checks** (`Mentee.try_lessons`): a lesson is a
  phrasing for a skill. JARVIS trains a *candidate* classifier with it, in a
  temporary directory, and accepts it only if it is understood afterwards
  and nothing he already got right is lost. A rejection says why, so the
  next lesson can be better: that is what Edith learns from him.
- **Both remember** (`Exchange`): every turn of the conversation in a
  transcript, the accepted lessons *staged* (never applied to the live
  corpus here), and Edith's own notes, which she reads at the start of the
  next session.

Nothing here retrains the live model or writes outside ``<data>/mentor``.
"""
