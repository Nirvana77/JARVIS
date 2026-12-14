"""Thinking aloud: the opening line JARVIS says while it works.

The owner, 2026-12-14: asked something that takes a while, JARVIS says at
once a remark on the request in the persona's own voice (JARVIS: a dry aside,
"Checking whether your diary has forgiven you yet, sir."), does it
meanwhile, and keeps talking until the answer is ready. One sentence, so an
answer that is ready early waits for no more than that. The local reasoner writes that line, in
the persona's voice, in parallel with the work. This module is its prompt
and the check on what comes back: an opening line says what is being done,
never the answer, so a line with a number the user did not say (a time, a
count, a temperature) is thrown away, and so is anything long.
"""

from __future__ import annotations

import re

#: one sentence, not a speech: an answer ready early waits only this long
MAX_WORDS = 16

#: labels whose request the reasoner may restate: skills. Not what the NLU
#: could not place (the reasoner would pretend to have understood it), and
#: not the session's own dialogs and actions.
_NOT_PARAPHRASED = frozenset({
    "unknown", "greeting", "goodbye", "shutdown", "teach", "edit_skill",
    "revert_skill", "remove_skill", "recall_memory", "forget_memory",
    "forget_fact", "correction", "learned_today", "undo_change",
})

#: the shape of the line, for requests unlikely to be asked: a small model
#: otherwise says the example back (live, 2026-12-14: "Light reading for a
#: Monday, sir." for "search black holes", the example's own request)
EXAMPLES = (
    ("what is next in my calendar", "Checking whether your diary has forgiven you yet, sir."),
    ("polish the armour", "Another evening of vanity maintenance, sir."),
)

SYSTEM = (
    "{character}\n\n"
    "The user has just asked you for something, and you are starting on it "
    "now. Before the answer, say ONE short sentence (at most 14 words): a "
    "remark on the request in your own voice and humour, which shows you "
    "understood it. If your character is witty, make it a dry aside. It is "
    "not done yet: never say \"I have\" or \"done\". Do NOT give the answer "
    "or any result: you do not know it yet. No numbers, times or names that "
    "the user did not say. A complete sentence: no trailing dots or dashes. "
    "Make it about THIS request; never reuse an example.\n\n"
    "Examples of the shape, for a dry, witty butler (other requests):\n"
    + "\n".join(f'"{heard}" -> "{said}"' for heard, said in EXAMPLES)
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


def first_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)
    return parts[0] if parts else ""


def acceptable(line: str, heard: str) -> str | None:
    """The sentence to speak, or None when it is no opening line. Only the
    first sentence: the answer, if it is ready meanwhile, waits for no more
    than that (the owner, 2026-12-14)."""
    line = " ".join((line or "").split()).strip().strip('"').strip("'").strip()
    line = first_sentence(line).strip().strip('"').strip("'").strip()
    if len(line.split()) > MAX_WORDS:
        # qwen3 likes a second clause after a dash ("Another inquiry into the
        # cosmos, sir—though I suspect …"): the first is the remark
        head = re.split(r"\s*(?:—|–| - |;)\s*", line, maxsplit=1)[0].rstrip(" ,")
        if head != line:
            line = head + "."
    if not line or len(line.split()) > MAX_WORDS:
        return None
    if not _numbers(line) <= _numbers(heard):
        return None  # a number nobody said: it is answering, and guessing
    if _DONE.search(line):
        return None  # "I have noted …" before anything is noted
    if re.search(r"(\.\.\.|…|[-–—,;:])$", line) or not re.search(r"[.!?]$", line):
        return None  # "how very..." — not a finished sentence
    if any(_same(line, said) for _heard, said in EXAMPLES):
        return None  # the example, said back
    return line


def _same(a: str, b: str) -> bool:
    words = lambda t: re.findall(r"[a-z']+", t.lower())  # noqa: E731
    return words(a) == words(b)
