"""Thinking aloud: the remark JARVIS opens with while it works.

The owner, 2026-12-14: asked something that takes a while, JARVIS opens with
a remark on the request, funny, in the voice of the character the persona is
based on ("like I'm speaking to the personality it is based on"), does the
request meanwhile, and keeps talking until the answer is ready.

The owner's limits: the remark has to be *written* fast, ``[persona]
ack_timeout_s`` (1.5 s) at most, else the plain line is said. Its length is
not limited by words or by how long it takes to say: it is asked to be
short, and only an essay is cut, to ``MAX_SENTENCES``.

This module is the prompt and the check on what comes back. The remark is
said before the answer exists, so it must not pretend to know it: a remark
with a number the user did not say, or that says the job is done, or that
trails off, is thrown away for the plain line.
"""

from __future__ import annotations

import re

#: the owner: "if it is an essay, that is the maximum: 3-5 sentences"
MAX_SENTENCES = 5

#: labels whose request the reasoner may remark on: skills. Not what the NLU
#: could not place (it would pretend to have understood), and not the
#: session's own dialogs and actions.
_NOT_PARAPHRASED = frozenset({
    "unknown", "greeting", "goodbye", "shutdown", "teach", "edit_skill",
    "revert_skill", "remove_skill", "recall_memory", "forget_memory",
    "forget_fact", "correction", "learned_today", "undo_change",
})

TASK = (
    "The user has just asked you for something, and you are starting on it "
    "now. Before the answer, make a remark on the request: genuinely funny, "
    "exactly as you would say it in the films, in your own voice and humour. "
    "Keep it short, usually a sentence or two. It is not done yet: never say "
    "\"I have\" or \"done\". Do NOT give the answer or any result: you do "
    "not know it yet. No numbers, times or names that the user did not say. "
    "Reply with only the remark."
)


def system(voice: str) -> str:
    """``voice``: the persona's character, and lines of its own as examples."""
    return f"{voice}\n\n{TASK}" if voice else TASK


#: it is not done yet: a remark that says it is, is saying the result
_DONE = re.compile(
    r"\b(i have|i've|has been|have been|is done|all done|done|is set|completed?)\b", re.I)


def paraphrasable(label: str) -> bool:
    return bool(label) and label not in _NOT_PARAPHRASED and not label.startswith("reply_")


def prompt(heard: str, what_it_does: str) -> str:
    return f'The user said: "{heard}"\nWhat you are about to do: {what_it_does}'


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", text or ""))


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def acceptable(line: str, heard: str) -> str | None:
    """The remark to say, or None when it is no opening remark."""
    line = " ".join((line or "").split()).strip().strip('"').strip("'").strip()
    # spoken, not read: qwen3 emphasises with markdown (live: "*dramatic*")
    line = re.sub(r"(\*{1,3}|_{1,3})(\S[^*_]*?\S|\S)\1", r"\2", line).replace("*", "")
    line = " ".join(sentences(line)[:MAX_SENTENCES])
    if not line:
        return None
    if not _numbers(line) <= _numbers(heard):
        return None  # a number nobody said: it is answering, and guessing
    if _DONE.search(line):
        return None  # "I have noted …" before anything is noted
    if re.search(r"(\.\.\.|…|[-–—,;:])$", line) or not re.search(r"[.!?]$", line):
        return None  # "how very..." — not a finished sentence
    return line
