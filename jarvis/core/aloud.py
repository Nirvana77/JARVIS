"""Thinking aloud: the opening line JARVIS says while it works.

The owner, 2026-12-14: asked something that takes a while, JARVIS says at
once what it understood and what it is about to do ("You'd like your next
appointment, sir. Let me look at the calendar."), does it meanwhile, and keeps
talking until the answer is ready. The local reasoner writes that line, in
the persona's voice, in parallel with the work. This module is its prompt
and the check on what comes back: an opening line says what is being done,
never the answer, so a line with a number the user did not say (a time, a
count, a temperature) is thrown away, and so is anything long.
"""

from __future__ import annotations

import re

#: an opening line, not a speech
MAX_WORDS = 22

#: labels whose request the reasoner may restate: skills. Not what the NLU
#: could not place (the reasoner would pretend to have understood it), and
#: not the session's own dialogs and actions.
_NOT_PARAPHRASED = frozenset({
    "unknown", "greeting", "goodbye", "shutdown", "teach", "edit_skill",
    "revert_skill", "remove_skill", "recall_memory", "forget_memory",
    "forget_fact", "correction", "learned_today", "undo_change",
})

SYSTEM = (
    "{character}\n\n"
    "The user has just asked you for something, and you are starting on it "
    "now. Say, in one short spoken sentence or two (at most 20 words), what "
    "you understood they want and what you are about to do. It is not done "
    "yet: say \"let me\" or \"I'll\", never \"I have\" or \"done\". Do NOT "
    "give the answer or any result: you do not know it yet. No numbers, "
    "times or names that the user did not say. Reply with only the line to "
    "speak.\n\n"
    "Example. The user said: \"what is next in my calendar\". You: "
    "\"Your next appointment, sir. Let me look at the calendar.\""
)

#: it is not done yet: a line that says it is, is saying the result
_DONE = re.compile(
    r"\b(i have|i've|has been|have been|is done|all done|done|is set|completed?)\b", re.I)


def paraphrasable(label: str) -> bool:
    return bool(label) and label not in _NOT_PARAPHRASED and not label.startswith("reply_")


def prompt(heard: str, what_it_does: str) -> str:
    return f'The user said: "{heard}"\nWhat you are about to do: {what_it_does}'


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", text or ""))


def acceptable(line: str, heard: str) -> str | None:
    """The line to speak, or None when it is no opening line."""
    line = " ".join((line or "").split()).strip().strip('"').strip("'").strip()
    if not line or len(line.split()) > MAX_WORDS:
        return None
    if not _numbers(line) <= _numbers(heard):
        return None  # a number nobody said: it is answering, and guessing
    if _DONE.search(line):
        return None  # "I have noted …" before anything is noted
    return line
