"""The words: one line per thing, and how several are said together.

Template lines in the persona's voice, filled from the alarm-stack's
annotations and cybernews's fields. The local LLM is not asked: an
announcement must say exactly what fired.
"""

from __future__ import annotations

from collections.abc import Iterable

from jarvis.attention.policy import Item

#: said one by one; the rest are counted
MAX_SAID = 3


def sentence(text: str) -> str:
    text = " ".join(str(text).split()).strip()
    if not text:
        return ""
    if text[-1] not in ".!?":
        text += "."
    return text[0].upper() + text[1:]


def lower_first(text: str) -> str:
    """A summary as a clause: whitespace tidied, the full stop dropped. The
    case is kept as written: lowering "Forgejo is down" would lose a name, so
    a summary always follows a colon instead."""
    return " ".join(str(text).split()).strip().rstrip(".")


def and_list(names: Iterable[str]) -> str:
    names = [n for n in names if n]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def combine(items: list[Item]) -> str:
    """Several held items in one announcement."""
    said = [sentence(i.line) for i in items[:MAX_SAID]]
    rest = len(items) - MAX_SAID
    if rest > 0:
        said.append(f"And {rest} more, sir; ask me for the alerts or the security news.")
    return " ".join(said)


def welcome_back(log: list[Item], still_firing: set[str]) -> str | None:
    """What happened while the owner was out, what is still wrong first."""
    if not log:
        return None
    alerts = [i for i in log if i.kind == "alert"]
    firing = [i for i in alerts if i.key in still_firing]
    over = [i for i in alerts if i.key not in still_firing]
    news = [i for i in log if i.kind == "news"]
    parts = ["Welcome back, sir."]
    if firing:
        parts.append(sentence("This is still a problem: " + and_list(lower_first(i.title) for i in firing[:MAX_SAID])))
    if over:
        parts.append(sentence(("This came and cleared while you were out: " if len(over) == 1
                               else "These came and cleared while you were out: ")
                              + and_list(lower_first(i.title) for i in over[:MAX_SAID])))
    if news:
        mine = [i for i in news if i.servers]
        line = f"{len(news)} security {'story' if len(news) == 1 else 'stories'} came in"
        if news:
            line += ", the first: " + lower_first(news[0].title)
        if mine:
            line += f"; {len(mine)} about your servers"
        parts.append(sentence(line))
    return " ".join(parts)
