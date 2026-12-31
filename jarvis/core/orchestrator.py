"""The orchestrator: a single async state machine driving the voice loop.

Replaces ``libs/command_helper.run()`` + the ``standby`` globals. One asyncio
loop owns the state; blocking work (mic, whisper, piper, wake) is pushed to a
thread with ``asyncio.to_thread``. Components are injected so tests can pass
fakes.

Turn:  wait for wake word -> open window -> record -> transcribe -> classify
       + slot-fill -> dispatch -> speak -> close window.

The ``_staged`` slot and ``_merge_gate`` are M2's seamless hot-swap (retrain
worker -> staged model -> swap only while idle). M2.5 moves everything after
the teach/edit/revert dialog into background learning jobs; their questions
and notices are spoken only at safe points (``_safe_point``) between turns.

M4: a transcript the NLU gives up on gets one more move before "didn't catch
that" — the local reasoner's guess at what was said, confirmed by voice and
then classified like any other command (``_unclear``).

M4.5: a sentence that is several commands is run as several (``_compound``,
no model needed); a turn that is still unclear after M4 is planned or answered
by the reasoner (``_think``); and every turn is remembered under the device
it came from (``_turn``, ``jarvis/core/memory.py``).

M7: every turn is logged (``_record``, ``jarvis/learning/``); a confirmed turn
teaches the classifier the words that were actually heard
(``_learn_phrasing``), retrained in batches at idle behind a regression gate
(``_retrain_phrasings``); "no, I meant …" undoes that (``_correction``).
A request nothing fits is built as a new skill (``_learn_capability``) and a
learned skill that raises is repaired (``_start_repair``), both without a
"Shall I keep it?".
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import datetime as _dt
import logging
import queue
import random
import re
import shutil
import sys
import threading
import time
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from jarvis.core.reasoner import SPEAK_RESERVE_S
from jarvis.core import aloud as _aloud
from jarvis.core import clock as _clock
from jarvis.core import forgetting as _forgetting
from jarvis.core import mishear as _mishear
from jarvis.core import reasoning as _reasoning
from jarvis.core import voice as _voice
from jarvis.factory import handover as _handover
from jarvis.core.interrupt import Cancelled as _Cancelled
from jarvis.core.interrupt import Interrupter
from jarvis.core.memory import LOCAL, Memory, is_device_id, same_text
from jarvis.factory import flows as _flows
from jarvis.factory.flows import (
    EditSkillFlow,
    FlowOutcome,
    LearningRequest,
    RemoveSkillFlow,
    RevertSkillFlow,
    TeachFlow,
    ask_yes_no,
    ask_yes_no_or_none,
)
from jarvis.factory.jobs import LearningJob, run_detached
from jarvis.factory.spec import SkillSpec
from jarvis.learning import Learning
from jarvis.learning.publish import SelfPublisher
from jarvis.nlu import compound as _compound
from jarvis.nlu import slots as _slots
from jarvis.nlu.classifier import UNKNOWN, Classifier
from jarvis.nlu.corpus import build_corpus
from jarvis.nlu.retrain_worker import RetrainWorker
from jarvis.skills.builtin import note as _note_skill
from jarvis.skills.registry import LEARNED_PACKAGE

#: a retrain normally takes seconds; past this the worker is presumed stuck
#: and the job is set aside out loud rather than waiting in silence forever
RETRAIN_TIMEOUT_S = 300.0

log = logging.getLogger(__name__)

State = Literal["idle", "listening", "thinking", "acting", "speaking"]

# intent tags handled inline by the orchestrator (not skills), and the action
# they map to. Everything else is either action "none" (canned reply) or a skill.
#: thinking aloud: at most this many "still working" lines in one turn
MAX_STILL = 8

_META_ACTIONS = {
    "greeting": "start",
    "goodbye": "exit",
    "shutdown": "shutdown",
    "teach": "teach",
    "edit_skill": "edit_skill",
    "revert_skill": "revert_skill",
    "remove_skill": "remove_skill",
    "recall_memory": "recall_memory",
    "forget_memory": "forget_memory",
    "forget_fact": "forget_fact",
    # M7
    "correction": "correction",
    "learned_today": "learned_today",
    # M8
    "undo_change": "undo_change",
}

#: A wrong guess at one of these costs a dialog, a skill's code or a device's
#: memory, so they need `nlu.meta_action_threshold`, not just "not unknown".
#: (`forget_fact` is not here: it always names what it would forget and asks,
#: and needs its own "forget …" lead-in instead — see `_forget_fact`.)
_GUARDED_ACTIONS = (
    "teach", "edit_skill", "revert_skill", "remove_skill", "forget_memory",
    # M7: undoes what the last turn taught
    "correction",
)

#: Skills whose argument is whatever was said: never one step of a chain
#: ("note that buy milk and call mum" is one note).
_DICTATION = frozenset({"note", "remember"})

#: how many facts "what do you remember?" reads out, newest last
_RECALL_SPOKEN = 5

#: `_reason_about_unclear`: the reasoner was asked and did not answer
_FAILED = object()

# NLU self-check probes run against a freshly-trained model before it's ever
# staged — a handful of the seed intents plus the new/changed skill's own
# examples. Keeps a bad retrain (e.g. one skill's examples drowning out the
# rest) from ever reaching a live conversation.
_SELF_CHECK_SEED_PROBES = (
    ("search black holes", "search"),
    ("open github", "open_app"),
    ("go to sleep", "goodbye"),
)

#: a background question answered unclearly this many times counts as "no"
_MAX_UNCLEAR_ANSWERS = 3

#: "No. What is the current date?": a leading no on a question asked again
_NO_LEAD = re.compile(r"^\s*(?:no|nope|nah|not that|wrong)\b[\s,.!]*", re.IGNORECASE)
_QUESTION = re.compile(
    r"^\s*(?:what|what's|whats|when|where|who|whose|why|how|which|is|are|was|were|"
    r"do|does|did|can|could|will|would|should|have|has)\b|\?\s*$",
    re.IGNORECASE,
)
#: a yes and nothing more: "yes", "yes please", "go ahead, sir"
_BARE_YES = re.compile(
    r"(?:(?:yes|yeah|yep|sure|ok|okay|please|go|ahead|do|it|of|course|absolutely|"
    r"definitely|indeed|right|sir|jarvis|hand|over|to|her|him|them)\b[\s,.!]*)+",
    re.IGNORECASE)


def _adds_to_yes(answer: str) -> bool:
    """Whether the owner said more than yes: what to pass on with the job."""
    answer = answer.strip()
    return bool(answer) and not _BARE_YES.fullmatch(answer)


#: two questions this alike (content words, Jaccard) are the same question
_SAME_QUESTION = 0.6

#: M7: two build requests this similar (MiniLM cosine) are the same request
_SAME_REQUEST = 0.85

#: M7: logged turns read back as regression probes for a phrasing retrain
_MAX_REGRESSION_PROBES = 200

#: M7: "no, I meant set a timer" -> "set a timer"
_MEANT = re.compile(
    r"\b(?:i\s+)?(?:meant|mean|said|wanted|asked\s+for|asked\s+you\s+to)\s+(?:to\s+)?(.+)$",
    re.IGNORECASE,
)


#: The edge a background job was asked from (``tts.connected_device_id``), set in the
#: job's own task: its notices, questions and announcement go to that device.
#: None for a job asked on the local mic — or anywhere, when nothing tells.
_ORIGIN: contextvars.ContextVar[str | None] = contextvars.ContextVar("job_origin", default=None)

#: An origin that follows the owner (known issue #26): said in the room they
#: last spoke in, else the one it was asked from.
_OWNER = "owner:"


def owner_origin(device: str | None) -> str:
    return _OWNER + (device or "")


@dataclass
class _Decision:
    """A background job's yes/no question, waiting for a safe point."""

    prompt: str
    future: asyncio.Future
    unclear: int = 0
    origin: str | None = None
    #: asked unprompted in standby already: not again until the next session
    offered: bool = False
    #: M12: answered in words (Claude Code's questions), not yes/no; the
    #: future gets the text, "" when no answer came
    free: bool = False
    #: the words of the clear answer ("Yes, and tell her to use Home
    #: Assistant"): what the owner added goes with the job
    words: str = ""
    #: M12: when a free question was last said (monotonic). Said once, then
    #: not again for ``_REASK_S`` (2026-12-30: said after every turn on the
    #: Voice PE, which heard the TV, timed out, and asked it again for ever)
    asked_at: float | None = None


#: how long an unanswered question of Edith's waits before it is said again
_REASK_S = 600.0
#: how long after a phrasing is learned "undo that" takes it back
_UNDO_LEARNED_S = 1800.0
#: what Whisper makes of a room with only the TV in it: no answer
_MISHEARD_NOTHING = re.compile(r"\s*(?:thank\s+you|thanks|you|bye|\W*)[.!]?\s*", re.IGNORECASE)

#: Her answer, with her name misheard or a word in front of it ("Can't Edith,
#: yes." for "Tell Edith, yes.", 2026-12-30): only while she is waiting
_LOOSE_NAMED = r"^(?:[\w']+\s+){{0,2}}?(?:the\s+)?(?:{who}|edit|edith's|eddie|edyth|eadie|edit's)\s*[,.:;]?\s+(?P<body>.+)$"
_BARE_ANSWER = re.compile(
    r"(?:(?:yes|no|yeah|yep|nope|nah|sure|okay|ok|fine|go\s+ahead|do\s+it|not\s+now|later|wait)"
    r"(?:[\s,]+(?:sir|please|jarvis))*)", re.IGNORECASE)


def _answer_for_her(text: str, name: str) -> str | None:
    """The owner's answer to a question of Edith's that is waiting: her name
    (or a mishearing of it) and the answer, or a bare yes/no. None if the
    sentence is something else."""
    who, body = _helper_body(text, name)
    body = re.sub(r"^(?:please\s+)|(?:,?\s+please)$", "", body, flags=re.IGNORECASE).strip()
    if _BARE_ANSWER.fullmatch(body.rstrip(",.!? ")):
        return body.rstrip(",.!? ")
    m = re.match(_LOOSE_NAMED.format(who=who), body, re.IGNORECASE)
    if m:
        answer = re.sub(r"^that\s+", "", m.group("body").strip().rstrip(",").strip(), flags=re.IGNORECASE)
        if answer and (_BARE_ANSWER.fullmatch(answer.rstrip(",.!? ")) or len(answer.split()) >= 2):
            return answer
    return None


#: The factory's numeric param types (``claude_client._CONTRACT``) in the
#: vocabulary of ``slots.extract_typed``. Strings and booleans are not guessed:
#: text extraction takes what follows "to"/"that", which for "add eggs to the
#: shopping list" is the wrong half, and a wrong value is worse than the
#: skill's own default.
_LEARNED_TYPES = {"integer": "number", "number": "number"}


def _learned_params(params: dict, text: str) -> dict:
    """A learned skill's declared params, by type (known issue #7: before
    this, "flip three coins" flipped one). What is not there is left out, so
    the skill's own default applies."""
    spec = {
        name: {"type": _LEARNED_TYPES[kind]}
        for name, decl in params.items()
        if isinstance(decl, dict) and (kind := decl.get("type")) in _LEARNED_TYPES
    }
    found = _slots.extract_typed(spec, text)
    for name, value in list(found.items()):
        if params[name].get("type") == "integer":
            found[name] = int(round(value))
    return found


#: "learn how to X" / "can you teach yourself to X": the request to learn, in
#: front of what is said to use the skill
_LEARN_LEAD_IN = re.compile(
    r"^\s*(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?"
    r"(?:learn|teach\s+yourself|figure\s+out|find\s+out|work\s+out)\s+(?:how\s+)?to\s+(?=\S)",
    re.IGNORECASE,
)
_BY_YOURSELF = re.compile(r"\s+(?:by|for)\s+yourself\s*$", re.IGNORECASE)


def _as_used(text: str) -> str:
    """A request to learn something, as the words that will use it: "Learn how
    to check the cluster status." → "check the cluster status". Those words,
    not the request, are the skill's name and its examples — or asking JARVIS
    to learn anything else nearby runs it (the watch, 2026-10-10). Anything
    without that lead-in is returned as it was said."""
    match = _LEARN_LEAD_IN.match(text)
    if not match:
        return text
    return _BY_YOURSELF.sub("", text[match.end():].strip().rstrip(".!?").strip())


#: Said to have JARVIS learn something, with what to learn after it: "learn
#: how to X", "can you teach yourself to X", "I want you to learn to X", "let
#: me teach you how to X" — at the start, or after a first sentence ("No,
#: that's not what I meant. Learn how to X."). Stricter than
#: ``_LEARN_LEAD_IN``: "find out how to X" is a question, and "I want to
#: learn to X" is about the speaker.
_ASKED_TO_LEARN = re.compile(
    r"(?:^|[.!?]\s+)"
    r"(?:(?:no|okay|ok|alright|right|so|then|well)[,.!]?\s+)?"
    r"(?:please\s+)?"
    r"(?:"
    r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?(?:learn|teach\s+yourself)"
    r"|i\s+(?:want|need)\s+you\s+to\s+learn"
    r"|i(?:'d|\s+would)\s+like\s+you\s+to\s+learn"
    r"|you\s+should\s+learn"
    r"|(?:let\s+me|i\s+(?:want|would\s+like|'d\s+like)\s+to)\s+teach\s+you"
    r")\s+(?:how\s+)?to\s+(?P<what>\S.*)$",
    re.IGNORECASE,
)
_POLITE_TAIL = re.compile(r"(?:[,\s]+(?:please|for\s+me|by\s+yourself|for\s+yourself))+\s*$", re.IGNORECASE)
#: a request to learn whose words already are a skill: confident, and close to
#: something it was trained on ("check my calendar" was recall at 0.67, 0.42)
#: the reason a job asked for by name gives the bridge: the factory never tried
ASKED_DIRECTLY = "Nothing: the owner asked for you by name, so JARVIS's factory did not try."

_KNOWN_CONFIDENCE = 0.7
_KNOWN_SIMILARITY = 0.75


def _learn_asked(text: str) -> str | None:
    """What a request to learn asks to learn: "Can you learn how to check my
    calendar?" → "check my calendar". ``None`` for anything else, including a
    request with nothing to learn in it ("I want to teach you something")."""
    match = _ASKED_TO_LEARN.search(text.strip())
    if not match:
        return None
    what = match.group("what").strip().rstrip(".!?").strip()
    what = _POLITE_TAIL.sub("", what).strip().rstrip(",").strip()
    return what or None


#: "How is Edith getting on?" (M12): the name is the owner's to choose
#: (``[claude_code] name``), so the classifier was never trained on it and the
#: question is caught by name, like a request to learn. Status, done and
#: finished too: "what is the status of Friday?" matched none of these on
#: 2026-12-17 and the reasoner called Friday a day of the week.
_PROGRESS_FORMS = (
    r"how(?:'s|\s+is|\s+are)\s+{who}\s+(?:doing|getting\s+on|coming\s+along|going|progressing|"
    r"getting\s+along)",
    r"what(?:'s|\s+is)\s+{who}\s+(?:doing|up\s+to|working\s+on|busy\s+with)",
    r"(?:tell\s+me\s+)?what\s+{who}\s+is\s+(?:doing|up\s+to|working\s+on|busy\s+with)",
    r"(?:any\s+)?(?:news|word|update)s?\s+(?:from|on)\s+{who}",
    r"how\s+far\s+(?:along\s+)?is\s+{who}",
    r"check\s+(?:on|in\s+(?:on|with))\s+{who}",
    r"(?:what(?:'s|\s+is)\s+)?(?:the\s+)?(?:status|progress)(?:\s+update)?\s+(?:of|from|on)\s+{who}",
    r"(?:what(?:'s|\s+is)\s+)?{who}(?:'s)?\s+(?:status|progress)",
    r"(?:is|has)\s+{who}\s+(?:done|finished|ready|still\s+(?:working|going|at\s+it|busy))",
    r"(?:how(?:'s|\s+is)|what(?:'s|\s+is))\s+the\s+progress",
)


def _helper_body(text: str, name: str) -> tuple[str, str]:
    """``(who, body)`` for the Edith catchers: the pattern of her names, and
    the sentence without "Jarvis," in front, its end, the "the" Whisper puts
    before her name, or the stop after a verb and her name ("Tell Edith, yes."
    and "Tell Edith. To send the code." on 2026-12-30, both not understood)."""
    names = {n for n in (name.strip(), "Claude Code", "Claude") if n}
    who = "(?:" + "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in sorted(names, key=len, reverse=True)) + ")"
    body = text.strip().rstrip(".!?").strip()
    body = re.sub(r"^(?:hey\s+)?jarvis[,.]?\s+", "", body, flags=re.IGNORECASE)
    body = re.sub(r"\bthe\s+(" + who + r")\b", r"\1", body, flags=re.IGNORECASE)
    body = re.sub(r"^((?:tell|ask|answer|let|(?:respond|reply)\s+to)\s+" + who + r"(?:'s\s+question)?)\s*[,.:;]\s*",
                  r"\1 ", body, flags=re.IGNORECASE)
    return who, body


def _progress_asked(text: str, name: str) -> bool:
    """Whether the owner asks how the Claude Code session is getting on."""
    who, body = _helper_body(text, name)
    return any(re.fullmatch(form.format(who=who) + r"(?:\s+(?:now|right\s+now|at\s+the\s+moment|so\s+far|today|then|yet))?", body, re.IGNORECASE)
               for form in _PROGRESS_FORMS)


#: "Send Edith a task to learn how to restart or shut down or wake up my PC
#: using the Home Assistant." (2026-12-24, the Voice PE): went to the
#: reasoner, which offered to learn the cluster status. Asked for by name,
#: the task goes to Claude Code at once: no factory, no "Shall I?".
_TASK_FORMS = (
    r"(?:send|give)\s+{who}\s+(?:a|the|this|that|one)\s+(?:task|job)\s+(?:of\s+|to\s+)?(?P<task>.+)",
    r"(?:ask|tell|get)\s+{who}\s+to\s+(?P<task>.+)",
    r"(?:have|let|get)\s+{who}\s+(?P<task>(?:learn|figure\s+out|work\s+out|find\s+out|build|make)\s+.+)",
    r"{who}\s*[,:]?\s+(?P<task>(?:learn|figure\s+out|work\s+out|find\s+out)\s+.+)",
    # "Learn with Edith how to fix the PC …" (2026-12-28, the Voice PE): went
    # to the pc skill, which shut the PC down.
    r"(?P<task>(?:learn|figure\s+out|work\s+out|find\s+out))\s+(?:together\s+)?with\s+{who}\s*[,:]?\s+(?P<how>how\s+to\s+.+)",
    r"(?:together\s+)?with\s+{who}\s*[,:]?\s+(?P<task>(?:learn|figure\s+out|work\s+out|find\s+out)\s+.+)",
    r"(?:hand|pass|give|send)\s+(?:it|this|that)\s+(?:over\s+)?to\s+{who}\s*[,:]\s*(?P<task>.+)",
)
_TASK_LEAD = re.compile(
    r"^(?:(?:learn|figure\s+out|work\s+out|find\s+out)\s+(?:how\s+)?to|how\s+to|to)\s+", re.IGNORECASE)


def _task_asked(text: str, name: str) -> str | None:
    """What the owner asks Claude Code ("Edith") by name to learn or do:
    "Ask Edith to learn how to turn off my PC" -> "turn off my PC"."""
    if _cancel_asked(text, name) or _progress_asked(text, name):
        return None
    who, body = _helper_body(text, name)
    body = re.sub(r"^(?:please\s+)|(?:,?\s+please)$", "", body, flags=re.IGNORECASE)
    for form in _TASK_FORMS:
        m = re.fullmatch(form.format(who=who), body, re.IGNORECASE)
        if m:
            task = m.groupdict().get("how") or m.group("task")
            task = _TASK_LEAD.sub("", task.strip()).strip().rstrip(",").strip()
            return task if len(task.split()) >= 2 else None
    return None


#: Talking with Edith while she works (2026-12-25): "ask Edith why …", "tell
#: Edith that …", "Edith, don't touch the lights". Checked after the task
#: forms, which they would otherwise swallow.
_Q_WORD = (r"(?:what|what's|why|how|whether|if|when|where|which|who|is|are|was|were|did|does|do|"
           r"can|could|will|would|has|have|should)\b")
_QUESTION_FORMS = (
    r"ask\s+{who}\s+(?P<body>" + _Q_WORD + r".+)",
    r"ask\s+{who}\s+(?P<body>about\s+.+)",
    r"(?:hey\s+)?{who}\s*[,:]\s*(?P<body>" + _Q_WORD + r".+)",
)
#: a one-word answer to a question of hers ("Tell Edith, yes.", 2026-12-30)
_SHORT_ANSWER = re.compile(r"(?:yes|no|yeah|yep|nope|sure|okay|ok|fine|done|ready|later)", re.IGNORECASE)
_MESSAGE_FORMS = (
    r"(?:respond|reply)\s+to\s+{who}(?:'s\s+question)?\s+(?:with|saying|that)\s+(?P<body>.+)",
    r"(?:respond|reply)\s+to\s+{who}(?:'s\s+question)?\s+(?P<body>.+)",
    r"answer\s+{who}(?:'s\s+question)?\s+(?:with\s+)?(?P<body>.+)",
    r"tell\s+{who}\s+(?:that\s+)?(?P<body>(?!to\b).+)",
    r"let\s+{who}\s+know\s+(?:that\s+)?(?P<body>.+)",
    r"(?:say|send)\s+(?:this\s+)?to\s+{who}\s*[,:]?\s*(?P<body>.+)",
    r"(?:send|give)\s+{who}\s+(?:a\s+)?message\s*[,:]?\s*(?:saying\s+)?(?:that\s+)?(?P<body>.+)",
    r"(?:hey\s+)?{who}\s*[,:]\s*(?P<body>.+)",
)


def _helper_asked(text: str, name: str) -> tuple[str, str] | None:
    """What the owner says to Claude Code ("Edith") by name: ("question",
    …), ("task", …) or ("message", …). None for anything else, and for the
    progress and cancel forms, which are caught before this."""
    if _cancel_asked(text, name) or _progress_asked(text, name):
        return None
    who, body = _helper_body(text, name)
    body = re.sub(r"^(?:please\s+)|(?:,?\s+please)$", "", body, flags=re.IGNORECASE)
    for form in _QUESTION_FORMS:
        m = re.fullmatch(form.format(who=who), body, re.IGNORECASE)
        if m:
            return "question", m.group("body").strip()
    task = _task_asked(text, name)
    if task is not None:
        return "task", task
    for form in _MESSAGE_FORMS:
        m = re.fullmatch(form.format(who=who), body, re.IGNORECASE)
        if m and (len(m.group("body").split()) >= 2 or _SHORT_ANSWER.fullmatch(m.group("body").strip())):
            return "message", m.group("body").strip().rstrip(",").strip()
    return None


#: "Switch to the laptop." / "Switch to this room." / "I'm in the living
#: room." (2026-12-30: went to the classifier, and nothing ever chose the
#: laptop). The room as said; ``RemoteServer.choose_room`` finds the device.
_ROOM_WORDS = (r"(?P<room>here|this\s+room|(?:the\s+)?(?:laptop|computer|living\s*room|lounge|bedroom"
               r"|voice\s*pe|voice\s+p\.?\s*e\.?))")
_ROOM_FORMS = (
    r"(?:please\s+)?(?:switch|move|change|go)(?:\s+(?:the\s+)?(?:mic|microphone|room|over|yourself|it))*"
    r"\s+(?:over\s+)?to\s+" + _ROOM_WORDS,
    r"(?:please\s+)?(?:use|listen\s+(?:to\s+me\s+)?(?:on|in|from)|answer\s+(?:me\s+)?(?:on|in|from))\s+" + _ROOM_WORDS,
    r"(?:please\s+)?(?:talk|speak|listen)\s+to\s+me\s+(?:in\s+|on\s+|from\s+)?" + _ROOM_WORDS,
    r"i(?:'m|\s+am)\s+(?:now\s+)?(?:in|at|by|on)\s+" + _ROOM_WORDS,
)


def _room_asked(text: str) -> str | None:
    """The room the owner chose, as said: "here", "laptop", "living room",
    "bedroom", "voice pe"; None for anything else."""
    body = text.strip().rstrip(".!?").strip()
    body = re.sub(r"^(?:hey\s+)?jarvis[,.]?\s+", "", body, flags=re.IGNORECASE)
    for form in _ROOM_FORMS:
        m = re.fullmatch(form + r"(?:\s+(?:now|instead|please))?", body, re.IGNORECASE)
        if m:
            room = re.sub(r"^the\s+", "", m.group("room").lower())
            room = re.sub(r"\s+", " ", room)
            if room == "this room":
                return "here"
            if room.startswith("voice"):
                return "voice pe"
            return "living room" if room in ("livingroom", "lounge") else room
    return None


#: "Repeat that." (2026-12-19, on the Voice PE after an announcement): went
#: to the reasoner twice, which had nothing to repeat. Caught before the
#: classifier, as the progress question is. Only what asks to hear the last
#: thing again: "repeat after me" and "repeat the news" are other requests.
_ASK = r"(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
_REPEAT_FORMS = (
    _ASK + r"(?:repeat|say)\s+(?:that|it)\s+again",
    _ASK + r"repeat(?:\s+(?:that|it|yourself|what\s+you\s+(?:just\s+)?said"
           r"|the\s+last\s+(?:thing|line|message|announcement)(?:\s+you\s+said)?))?(?:\s+again)?",
    r"what\s+did\s+you\s+(?:just\s+)?say",
    r"come\s+again",
    r"pardon(?:\s+me)?",
    r"i\s+did(?:n't|\s+not)\s+(?:catch|hear)\s+(?:that|you)",
)


def _repeat_asked(text: str) -> bool:
    """Whether the owner asks to hear the last thing JARVIS said again."""
    body = re.sub(r"[,.!?]", " ", text.strip().lower())
    body = re.sub(r"\s+", " ", body).strip()
    body = re.sub(r"^(?:hey\s+)?jarvis\s+", "", body)
    body = re.sub(r"\s+jarvis$", "", body)
    body = re.sub(r"^(?:sorry|excuse\s+me)\s+", "", body)
    return any(re.fullmatch(form + r"(?:\s+please)?", body) for form in _REPEAT_FORMS)


#: "Cancel the request, Edith." (2026-12-18, said and not understood): stop
#: the session. Caught by name like the progress question; the name is what
#: keeps "cancel the timer" and "stop the music" out of it.
_CANCEL_VERB = r"(?:cancel|stop|abort|halt|call\s+off)"
_CANCEL_FORMS = (
    _CANCEL_VERB + r"\s+{who}",
    _CANCEL_VERB + r"\s+(?:the|that|this|my|your)\s+(?:request|job|task|work|build)(?:\s+(?:to|for|from|of|with))?,?\s+{who}",
    _CANCEL_VERB + r"\s+{who}(?:'s)?\s+(?:request|job|task|work|build)",
    _CANCEL_VERB + r"\s+what\s+{who}\s+is\s+doing",
    r"tell\s+{who}\s+to\s+(?:stop|cancel|give\s+up|abort)",
    r"{who},?\s+" + _CANCEL_VERB + r"(?:\s+(?:that|it|now))?",
)


def _cancel_asked(text: str, name: str) -> bool:
    """Whether the owner calls off what the Claude Code session is doing."""
    names = {n for n in (name.strip(), "Claude Code", "Claude") if n}
    who = "(?:" + "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in sorted(names, key=len, reverse=True)) + ")"
    body = text.strip().rstrip(".!?").strip()
    body = re.sub(r"^(?:hey\s+)?jarvis[,.]?\s+", "", body, flags=re.IGNORECASE)
    body = re.sub(r"^(?:please\s+)|(?:,?\s+please)$", "", body, flags=re.IGNORECASE)
    return any(re.fullmatch(form.format(who=who) + r"(?:\s+(?:now|then|please))?", body, re.IGNORECASE)
               for form in _CANCEL_FORMS)


def _minutes_said(m: int) -> str:
    if m < 1:
        return "a moment"
    if m < 60:
        return "a minute" if m == 1 else f"{m} minutes"
    h, rest = divmod(m, 60)
    hours = "an hour" if h == 1 else f"{h} hours"
    return hours if rest < 5 else f"{hours} and {rest} minutes"


_YOURS = {"my": "your", "me": "you", "i": "you", "mine": "yours", "myself": "yourself", "i'm": "you're"}


def _yours(what: str) -> str:
    """The owner's words said back to them: "check my calendar" → "check your calendar"."""
    return " ".join(_YOURS.get(w.lower(), w) for w in what.split())


class Orchestrator:
    def __init__(
        self,
        *,
        config,
        wake,
        mic,
        stt,
        tts,
        nlu,
        persona,
        registry,
        intent_meta: dict,
        slot_extract=_slots.extract,
        reasoner=None,
        memory: Memory | None = None,
        claude_client=None,
        sandbox=None,
        train_and_load=None,
        allow_shutdown: bool = True,
        knowledge=None,
        learning: Learning | None = None,
        publisher=None,
        handover=None,
        helper=None,
    ) -> None:
        self.config = config
        #: False under `serve`: the brain is a server, and "shut down" said to
        #: an edge only stands it by — nobody is at the AI PC to restart it.
        self.allow_shutdown = allow_shutdown
        self.wake = wake
        self.mic = mic
        self.stt = stt
        self.tts = tts
        self.nlu = nlu
        self.persona = persona
        self.registry = registry
        self.intent_meta = intent_meta
        self._slot_extract = slot_extract
        # M4: the optional local LLM (Ollama). Only ever asked for a guess at
        # a misheard command, which is then confirmed and re-classified —
        # never for understanding or dispatch. None / unavailable: skipped.
        self.reasoner = reasoner
        # M4.5: per-device memory — the recent conversation and lasting
        # facts. Without one handed in (tests), facts stay in RAM.
        self.memory = memory if memory is not None else Memory(
            None,
            turns=config.memory.turns,
            idle_forget_s=config.memory.idle_forget_s,
            max_facts=config.memory.max_facts,
        )
        #: "repeat that": each device's last answer and the last announcement,
        #: as (order, text); order is a counter, so the later one always wins
        self._last_said: dict[str, tuple[int, str]] = {}
        self._announced: tuple[int, str] | None = None
        self._said_order = 0
        #: what has been said back in the turn in flight (None between turns)
        self._turn_said: list[str] | None = None
        #: the `note` skill's own log, which "forget about …" also edits
        self._notes_file = config.skill_data_dir(_note_skill.MANIFEST.name) / _note_skill.NOTES_FILE
        # M2: the skill factory. Both are best-effort — a missing Anthropic key
        # or sandbox degrades `teach`/`edit_skill` to a spoken "can't do that
        # right now", never a hard crash (same pattern as the reasoner).
        self.claude_client = claude_client
        self.sandbox = sandbox
        # M2.5: `async (examples) -> ("ok", (TrainResult, classifier)) |
        # ("error", message)`. Default: a worker-process retrain + load;
        # tests inject a fake (no process, no fastembed).
        self._train_and_load = train_and_load or self._default_train_and_load

        self.state: State = "idle"
        self.standby = True
        self.running = False
        #: M9: called (no arguments, on the loop) after each wake session ends:
        #: the attention loop's "a conversation just ended, a good moment"
        self.session_listeners: list = []
        self._staged = None  # M2: a gate-passed replacement (nlu, registry)
        self._pending_announcement: str | None = None
        self._announcement_origin: str | None = None
        # M2.5: background learning. `_jobs` is name -> task in queue order;
        # jobs run one at a time (each waits for `_last_job`).
        self._jobs: dict[str, asyncio.Task] = {}
        #: M12: the Claude bridge client (None: declines stay declines), what
        #: was passed on of each job, and the task following each
        self.handover = handover
        #: the server's rooms (``owner_room``, ``choose_room``), under serve
        self.rooms = None
        #: the bridge for "what is Edith doing?" only, on a brain that does
        #: not hand over (``[claude_code]`` off, url and token set)
        self.helper = helper
        self.handover_state = _handover.HandoverState(config.learning_dir / "handover.json")
        self._handovers: dict[str, asyncio.Task] = {}
        self._last_job: asyncio.Task | None = None
        self._notices: list[tuple[str, str | None]] = []  # (text, origin)
        self._decisions: list[_Decision] = []
        self._in_session = False
        self._idle_task: asyncio.Task | None = None
        # M5: the knowledge base (or None when it is off). Skills reach it
        # through the registry; the orchestrator only runs its re-scan task.
        self.knowledge = knowledge
        self._knowledge_task: asyncio.Task | None = None

        # Optional mid-command interrupt (Enter, and off-by-default voice
        # barge-in). Self-contained utility — see jarvis/core/interrupt.py.
        self._interrupter = Interrupter(config)

        # The persona's rewrite picks style lines by similarity: let it use the
        # classifier's MiniLM (whichever is live) rather than load a second one
        lend = getattr(persona, "use_embed", None)
        if callable(lend):
            lend(lambda text: self.nlu.embed(text))

        # M7: learning from every turn. Without one handed in (tests), the
        # stores are in RAM.
        self.learning = learning if learning is not None else Learning.in_memory(config)
        self._clock = time.monotonic
        #: the log line of the turn in flight (None between turns)
        self._record: dict | None = None
        #: the classifier's full verdict on the turn in flight, when it gave one
        self._last_prediction = None
        #: the last skill that ran, for "no, I meant …"
        self._last_skill: dict | None = None
        #: an unsure turn that ran: learned unless the next turn corrects it
        self._provisional: dict | None = None
        self._phrasing_task: asyncio.Task | None = None
        self._phrasings_added_at = self._clock()
        #: phrasings this brain learned since it started. Only these trigger
        #: its retrain: another brain on the same data/ retrains its own, and
        #: each picks up the other's at its next start (corpus digest)
        self._own_phrasings: set[str] = set()
        #: what "now" is before the time zone is applied (tests pin it)
        self._clock_now = lambda: _dt.datetime.now(_dt.timezone.utc)
        #: the last turn's log line (+ "at"), for "asked again" (`_retry_of`)
        self._previous: dict | None = None
        #: while a question asked again is being retried: the turn it repeats
        #: and every label that already answered it wrongly
        self._retry: dict | None = None
        #: M8: rewrites JARVIS made of its own skills, newest last —
        #: {"name", "previous" (source, or None for the packaged builtin),
        #: "override", "left" (probation uses to go)}. In RAM: a restart ends
        #: probation and forgets what "undo that" would undo
        self._self_changes: list[dict] = []
        #: (when, id) of the last phrasing this brain learned: what "undo
        #: that" takes back when it is newer than a rewrite (2026-12-30: a
        #: misheard "vent room light" learned, and "undo your last skill"
        #: had nothing to undo)
        self._last_learned: tuple[float, str] | None = None
        #: M8: commits JARVIS's kept rewrites to its own branch (no token: off)
        self.publisher = publisher if publisher is not None else SelfPublisher("")
        self._publishing: set[asyncio.Task] = set()

    @property
    def busy(self) -> bool:
        return self.state != "idle"

    @property
    def interrupter(self) -> Interrupter:
        """M3: the remote link cancels the current listen through this, so the
        edge's ``interrupt`` takes exactly the path Enter takes."""
        return self._interrupter

    # -- speaking ---------------------------------------------------------

    async def _speak(self, text: str) -> None:
        if not text:
            return
        if self._turn_said is not None:
            self._turn_said.append(text)
        await self._say_now(text)

    def _speech_lock(self) -> asyncio.Lock:
        """One line at a time: a filler and the answer never overlap. One
        lock per event loop (tests run one orchestrator in several)."""
        loop = asyncio.get_running_loop()
        held = getattr(self, "_speech_lock_for", None)
        if held is None or held[0] is not loop:
            held = (loop, asyncio.Lock())
            self._speech_lock_for = held
        return held[1]

    async def _say_now(self, text: str) -> None:
        async with self._speech_lock():
            await asyncio.to_thread(self.tts.say, text)
            # Half-duplex: while JARVIS was speaking, the mic recorded its own
            # voice. Let the tail settle, then drop those frames so the wake
            # word and the VAD don't trigger on them. (Real echo cancellation /
            # barge-in is M6.)
            await asyncio.sleep(0.2)
            self._drain_mic()

    async def _think_aloud(self, label: str, text: str) -> None:
        """The owner, 2026-12-14: JARVIS talks while it works, until the
        answer is ready. The work started with the turn; if no answer is out
        ``ack_after_s`` in, say an opening line about the request (the local
        reasoner's, written meanwhile, or the plain ``thinking`` line), then
        a ``still_thinking`` line after every ``still_every_s`` of silence,
        ``MAX_STILL`` at most. None of it is part of what the turn said.
        Cancelled with the turn; a line already started is finished."""
        options = self.config.persona
        if options.ack_after_s <= 0:
            return
        started = time.monotonic()
        opening = None
        if self._may_paraphrase(label):
            opening = asyncio.ensure_future(
                run_detached(self._opening_line, label, text, name="opening-line"))
        try:
            await asyncio.sleep(options.ack_after_s)
            if self._answered():
                return
            line = None
            if opening is not None:
                left = options.ack_timeout_s - (time.monotonic() - started)
                try:
                    line = await asyncio.wait_for(asyncio.shield(opening), timeout=max(0.0, left))
                except Exception:  # noqa: BLE001 — late or failed: the plain line
                    line = None
            if not await self._filler(line or self.persona.line("thinking", "")):
                return
            last = None
            for _ in range(MAX_STILL):
                if options.still_every_s <= 0:
                    return
                await asyncio.sleep(options.still_every_s)
                line = self.persona.line("still_thinking", "")
                for _retry in range(4):  # not the same line twice running,
                    if line != last:  # unless the persona has only the one
                        break
                    line = self.persona.line("still_thinking", "")
                if not await self._filler(line):
                    return
                last = line
        finally:
            if opening is not None and not opening.done():
                opening.cancel()

    def _may_paraphrase(self, label: str) -> bool:
        reasoner = self.reasoner
        if reasoner is None or not getattr(reasoner, "available", False):
            return False
        if not _aloud.paraphrasable(label):
            return False
        try:
            return label in self.registry.names()
        except Exception:  # noqa: BLE001 — a fake without a roster
            return False

    def _opening_line(self, label: str, text: str) -> str | None:
        """Blocking: the reasoner's opening line for this request, or None."""
        try:
            what = self.registry.manifest(label).description
        except Exception:  # noqa: BLE001
            what = label.replace("_", " ")
        voice_prompt = getattr(self.persona, "voice_prompt", None)
        if callable(voice_prompt):
            voice = voice_prompt(text)
        else:
            character = getattr(self.persona, "character", None)
            voice = character() if callable(character) else ""
        reply = self.reasoner.generate(
            _aloud.system(voice), _aloud.prompt(text, what),
            temperature=0.8, timeout=self.config.persona.ack_timeout_s,
        )
        return _aloud.acceptable(reply, text)

    def _answered(self) -> bool:
        said = self._turn_said
        return said is None or bool(said)

    async def _filler(self, line: str) -> bool:
        """Say ``line`` while the turn works, unless its answer (or a question)
        is already out. False: nothing was said, and nothing more will be."""
        if not line or self._answered():
            return False
        if not getattr(self.tts, "wants_fillers", True):
            # M10: a text room (the Voice PE through Home Assistant) hears the
            # whole answer at the end, where a filler is only a prefix.
            return False
        log.info("thinking aloud: %r", line)
        # shielded: cancelling the turn's filler must not cut a line in half
        # and let the answer start over it
        await asyncio.shield(self._say_now(line))
        return True

    async def _phrase(self, text: str, skill: str | None = None) -> str:
        """The line to speak for ``text``. A skill whose lines are written in
        the active persona's voice (``SkillManifest.voice``) is spoken as
        written. Anything else gets the persona's rewrite — an Ollama call
        (0.4–0.9 s on the cluster's qwen3:8b), so off the event loop (known
        issue #16), and checked for facts it dropped (``jarvis/core/voice.py``)."""
        if skill is not None and self._voiced(skill):
            return text
        return await asyncio.to_thread(self.persona.phrase, text)

    def _voiced(self, skill: str) -> bool:
        try:
            voice = self.registry.manifest(skill).voice
        except Exception:  # noqa: BLE001 — not a registered skill / a fake
            return False
        return bool(voice) and voice == getattr(self.persona, "name", None)

    async def _enter_standby(self) -> None:
        """Drop to standby, and tell the speaker *before* saying so.

        A remote edge on a battery (the watch) powers down on standby. The
        spoken line is persona text — and "Standing by, sir." is also a wake
        acknowledgement — so it gets a signal it can trust instead, early
        enough to skip playing the line. Speakers without the hook (the local
        one, the fakes) are unaffected.
        """
        self.standby = True
        notify = getattr(self.tts, "entering_standby", None)
        if callable(notify):
            await asyncio.to_thread(notify)
        await self._speak(self.persona.line("standby"))

    def _drain_mic(self) -> None:
        drain = getattr(self.mic, "drain", None)
        if callable(drain):
            drain()

    # -- wake -----------------------------------------------------------------

    async def _await_wake(self) -> str:
        """Block until the wake word fires (``"wake"``) or a background
        question is due for the connected edge (``"offer"``). ``""`` if the
        loop was stopped."""
        await asyncio.to_thread(self.wake.reset)
        self._drain_mic()
        while self.running:
            if self._offer_due():
                return "offer"
            try:
                frame = await asyncio.to_thread(self.mic.read, 1.0)
            except queue.Empty:
                continue
            if await asyncio.to_thread(self.wake.triggered, frame):
                return "wake"
        return ""

    # -- one wake session --------------------------------------------------

    async def _transcribe(self, audio, cancel: threading.Event) -> str:
        # No lock: faster-whisper / CTranslate2 tolerate concurrent calls, and an
        # abandoned decode must not block the new one. `cancel` stops it between
        # decoded segments (a single segment can't be halted mid-decode).
        return await asyncio.to_thread(self.stt.transcribe, audio, cancel)

    async def _capture(self, window: float, grace: float, min_speech: int = 3):
        """Record one utterance. Returns the float32 audio, or raises
        :class:`_Cancelled` if Enter was pressed."""
        self._interrupter.clear()
        self.state = "listening"
        audio = await asyncio.to_thread(
            self.mic.record_utterance,
            window,
            self.config.capture.silence_s,
            grace,
            self._interrupter.cancel_flag,
            min_speech,
        )
        if self._interrupter.cancelled_during_capture():
            raise _Cancelled("listening")
        return audio

    async def _next_utterance(self, window: float, grace: float) -> str:
        """Capture a command and transcribe it. An interrupt (Enter, or opt-in
        voice barge-in) is handled by ``self._interrupter``. Returns the
        transcript, or "" for silence."""
        audio = await self._capture(window, grace)
        if audio is None or len(audio) == 0:
            return ""

        while True:
            self.state = "thinking"
            stt_cancel = threading.Event()
            work = asyncio.ensure_future(self._transcribe(audio, stt_cancel))
            kind, value = await self._interrupter.guard_transcription(
                work, stt_cancel, self.mic
            )
            if kind == "barge":
                self.state = "listening"
                audio = value
                continue
            if value:
                # an answer to a question JARVIS asked is a turn of its own
                self._start_turn_clock()
            return value

    def _start_turn_clock(self) -> None:
        """The owner, 2026-12-14: answer within ``answer_within_s`` of the
        turn's first words reaching the brain. The remote link knows when
        that was (the hold window may have kept them a while); anywhere else
        it is now. Every reasoner call in the turn gets only what is left."""
        reasoner = self.reasoner
        if reasoner is None:
            return
        now = time.monotonic()
        started = getattr(self.stt, "turn_started", None)
        if not isinstance(started, (int, float)) or started > now:
            started = now
        reasoner.deadline = started + self.config.reasoner.answer_within_s - SPEAK_RESERVE_S

    def _end_turn_clock(self) -> None:
        if self.reasoner is not None:
            self.reasoner.deadline = None

    async def _ask(self, prompt: str) -> str:
        """M2: speak a follow-up question and capture the reply, reusing the
        normal capture/transcribe path (no wake word needed — used by the
        teach/edit_skill/revert_skill dialogs)."""
        await self._speak(prompt)
        text = await self._next_utterance(
            self.config.capture.window_timeout_s, self.config.capture.follow_up_s
        )
        # Unlike the always-on line for a normal command, this is verbose-only
        # (-v/--debug) — these free-text dialog answers aren't classified, so
        # there's no intent/confidence to show, just the raw transcription.
        if log.isEnabledFor(logging.INFO):
            self._print_heard(text)
        return text

    async def _ask_yes_no(self, prompt: str) -> bool:
        return await ask_yes_no(self._ask, prompt)

    async def _confirmed(self, prompt: str) -> bool:
        """A clear, whole-word yes — nothing else. For anything that would
        act on a guess or destroy something: "I'm unsure" has "sure" in it
        and "incorrect" has "correct", and neither is consent."""
        return await ask_yes_no_or_none(self._ask, prompt) is True

    def _interrupted(self) -> bool:
        """Enter, or the edge's button, since the last listen began (each
        capture clears it). A turn that takes several steps checks between
        them, because nothing else would."""
        return self._interrupter.cancel_flag.is_set()

    async def _session(self) -> None:
        """One wake: the first command plus any follow-ups spoken within
        ``capture.follow_up_s``, then a spoken transition to standby.

        The follow-up window is why JARVIS does not drop to standby the instant
        a command finishes — you can keep talking without saying the wake word
        again, and only a quiet ``follow_up_s`` ends the session.
        """
        acked = False
        window = self.config.capture.window_timeout_s
        grace = 2.0  # first capture bails fast if the user says nothing

        while self.running:
            try:
                text = await self._next_utterance(window, grace)
            except _Cancelled as exc:
                print(f"  (cancelled {exc} — still listening)", flush=True)
                acked = True
                window = grace = self.config.capture.follow_up_s
                continue

            if not text:
                if not acked:
                    # only the wake word so far — acknowledge, then wait longer
                    await self._speak(self.persona.line("wake_ack"))
                    acked = True
                    grace = window
                    continue
                break  # follow-up window lapsed quietly

            acked = True
            label, confidence = await self._classify_and_report(text)
            try:
                await self._turn(label, text, confidence)
            finally:
                self._end_turn_clock()

            if not self.running or self.standby:
                return  # shutdown / explicit goodbye already handled the exit

            # Safe point: no turn is in flight between here and the next
            # capture. A staged retrain is promoted now, not just at the outer
            # wake-session boundary (PRD/milestone-2-skill-factory.md decision
            # 1), and background learning jobs get their notices spoken and
            # their questions asked (PRD/milestone-2.5-background-learning.md).
            await self._safe_point()

            window = grace = self.config.capture.follow_up_s

        # nobody said "no, I meant …" before the session ended
        self._commit_provisional()
        if self.running:
            # before the drop to standby: a finished job's question shouldn't
            # have to wait for the next wake word
            await self._safe_point()
            await self._enter_standby()

    def _print_heard(self, text: str) -> None:
        asr = getattr(self.stt, "last_avg_logprob", None)
        asr_note = f"  (asr {asr:+.2f})" if asr is not None else ""
        print(f'  heard   : "{text}"{asr_note}')

    async def _classify_and_report(self, text: str) -> tuple[str, float]:
        """Classify ``text`` and print what was heard / what it resolved to.

        Printed on every turn (not gated on -v) so it's obvious why JARVIS did
        what it did when recognition is shaky.
        """
        explain = getattr(self.nlu, "explain", None)
        if callable(explain):
            p = await asyncio.to_thread(explain, text)
            top = " · ".join(f"{lbl} {prob:.2f}" for lbl, prob in p.ranking[:3])
            self._print_heard(text)
            print(f"  intent  : {p.label}  (conf {p.confidence:.2f}, sim {p.similarity:.2f})")
            print(f"  ranked  : {top}")
            log.info("heard %r -> %s (%.2f)", text, p.label, p.confidence)
            self._last_prediction = (text, p)
            return p.label, p.confidence
        label, confidence = await asyncio.to_thread(self.nlu.predict, text)
        print(f'  heard   : "{text}"   -> {label} ({confidence:.2f})')
        return label, confidence

    # -- dispatch (also the unit-test entry point) --------------------------

    def _device(self) -> str:
        """Which device this turn came from: the edge's id under `serve`
        (``RemoteLink.device_id``), else ``local``."""
        device = getattr(self.mic, "device_id", None)
        return device if is_device_id(device) else LOCAL

    async def _turn(self, label: str, text: str, confidence: float) -> None:
        """One turn of a session: handled, then remembered — what was heard
        and what was said back — under the device it came from.

        A cancel (Enter, the edge's button) during a question asked from
        inside the turn ends the turn, not the loop."""
        device = self._device()
        self.memory.focus(device)
        repeated = self._retry_of(device, label, text)
        if repeated is not None:
            # the answer it repeats was wrong: whatever that turn taught goes
            if self._provisional is not None and self._provisional["turn"] == repeated["id"]:
                self._provisional = None
        elif _META_ACTIONS.get(label) != "correction":
            self._commit_provisional()
        self._record = self._new_record(device, label, text, confidence)
        self._turn_said = []
        aloud = asyncio.ensure_future(self._think_aloud(label, text))
        try:
            if repeated is not None:
                await self._retry_differently(text, repeated)
            else:
                await self.handle(label, text, confidence)
        except _Cancelled as exc:
            print(f"  (cancelled {exc} — still listening)", flush=True)
            self._note(outcome="cancelled")
        finally:
            aloud.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await aloud
            said, self._turn_said = self._turn_said, None
            record, self._record = self._record, None
            if said:
                self._last_said[device] = (self._next_said(), " ".join(said))
            if said is not None:  # None: the turn was "forget everything"
                self.memory.device(device).add_turn(text, " ".join(said))
                record["said"] = " ".join(said)
                record.setdefault("path", self._default_path(label))
                record.setdefault("outcome", "ok")
                if self.learning.settings.log:
                    self.learning.log.append(record)
                self._previous = dict(record, at=self._clock())

    # -- "repeat that" (2026-12-19) ----------------------------------------------------

    def _next_said(self) -> int:
        self._said_order += 1
        return self._said_order

    def note_announced(self, text: str) -> None:
        """An announcement was said (the attention loop's ``Announcer``):
        "repeat that" after it, in any room, says it again."""
        if text:
            self._announced = (self._next_said(), text)

    async def _choose_room(self, room: str) -> None:
        """"Switch to the laptop": the room JARVIS answers in from now on, and
        where Edith's questions go (``RemoteServer.choose_room``)."""
        rooms = getattr(self, "rooms", None)
        if rooms is None:
            await self._speak("There is only the one room here, sir.")
            return
        chosen = rooms.choose_room(room, self._listening_device())
        if chosen is None:
            await self._speak(f"I have no {room} connected just now, sir.")
            return
        await self._speak(f"Very good, sir. I'll answer you on the {chosen} from now on.")

    async def _repeat(self) -> None:
        """Say again the last thing said here: this device's last answer or
        the last announcement, whichever came later. Not run again: said."""
        self._note_path("repeat")
        mine = self._last_said.get(self._device())
        last = max((x for x in (mine, self._announced) if x is not None), default=None)
        if last is None:
            await self._speak(self.persona.line("repeat_nothing", "I haven't said anything to repeat, sir."))
            return
        await self._speak(last[1])

    # -- asked again: the answer was wrong (the owner, 2026-10-03) ----------------------

    def _retry_of(self, device: str, label: str, text: str) -> dict | None:
        """The previous turn, when this one asks its question again: within
        the correction window, from the same device, a question both times,
        and either the same question in other words or led by a "no". A
        command said twice ("flip a coin") is just done twice."""
        prev = self._previous
        if prev is None or self.standby:
            return None
        name = self._helper_name()
        if (_progress_asked(text, name) or _cancel_asked(text, name) or _repeat_asked(text)
                or _room_asked(text) is not None or _helper_asked(text, name) is not None):
            # answered from the bridge, each time: asking again is asking again
            # (2026-12-18: the third "what is Edith doing?" went to the reasoner)
            return None
        if prev.get("device") != device:
            return None
        if self._clock() - prev.get("at", 0.0) > self.learning.settings.correction_window_s:
            return None
        if prev.get("path") in ("unknown", "build") or prev.get("outcome") == "declined":
            return None  # nothing was answered: asking again is just asking
        if any(
            c["name"] == prev.get("skill") and c.get("at", 0.0) > prev.get("at", 0.0)
            for c in self._self_changes
        ):
            return None  # the skill was rewritten since: the new version gets its turn
        body, said_no = _strip_no(text)
        before, _ = _strip_no(prev.get("heard", ""))
        if not (_QUESTION.search(body) and _QUESTION.search(before)):
            return None
        if said_no or _same_question(body, before):
            return prev
        return None

    async def _retry_differently(self, text: str, prev: dict) -> None:
        """Answer a question asked again some other way than last time: what
        answered it then is ruled out, the reasoner is told the last answer
        did not help, and whatever this finds is learned for both phrasings
        — or, if nothing does, it is learned as a new skill."""
        body, _ = _strip_no(text)
        avoid = set(prev.get("avoid", [])) | {prev.get("label"), prev.get("skill")}
        avoid.discard(None)
        avoid.discard(UNKNOWN)
        self._note(path="retry", retries=prev["id"], avoid=sorted(avoid))
        if prev.get("learned"):
            try:
                self.learning.phrasings.remove(prev["learned"], reason="asked again")
            except OSError as exc:
                log.error("could not undo phrasing %s: %s", prev["learned"], exc)
        print(f'  retry   : asked again — not {", ".join(sorted(avoid))} this time')
        self._retry = {"prev": prev, "avoid": avoid}
        try:
            await self._unclear(body)
        finally:
            self._retry = None

    def _avoided(self, label: str) -> bool:
        return self._retry is not None and label in self._retry["avoid"]

    def _learn_retried(self, label: str, why: str) -> None:
        """A retry found what the first wording meant as well."""
        if self._retry is not None:
            self._learn_phrasing(self._retry["prev"]["heard"], label, why)

    # -- M7: the interaction log -------------------------------------------------

    def _new_record(self, device: str, label: str, text: str, confidence: float) -> dict:
        record = {
            "id": self.learning.log.new_id(),
            "device": device,
            "heard": text,
            "label": label,
            "confidence": round(float(confidence), 3),
        }
        if self._last_prediction is not None and self._last_prediction[0] == text:
            ranking = self._last_prediction[1].ranking
            if len(ranking) > 1:
                record["runner_up"] = [ranking[1][0], round(float(ranking[1][1]), 3)]
        version = getattr(self.nlu, "version", None)
        if isinstance(version, int):
            record["model"] = version
        self._last_prediction = None
        return record

    def _note(self, **fields) -> None:
        """Fill in the turn's log line (a no-op outside a turn)."""
        if self._record is not None:
            self._record.update(fields)

    def _note_path(self, path: str) -> None:
        """The path a turn took, unless an outer step already named it: a
        mishearing that runs a skill stays a ``mishear``."""
        if self._record is not None:
            self._record.setdefault("path", path)

    def _default_path(self, label: str) -> str:
        if label == UNKNOWN:
            return "unknown"
        action = _META_ACTIONS.get(label, self._action_for(label))
        return "reply" if action == "none" else action

    async def handle(self, label: str, text: str, confidence: float = 1.0) -> None:
        if not self.standby and _repeat_asked(text):
            await self._repeat()
            return
        if not self.standby and await self._answered_her(text):
            return
        if not self.standby and (room := _room_asked(text)) is not None:
            await self._choose_room(room)
            return
        if not self.standby and _cancel_asked(text, self._helper_name()):
            await self._cancel_helper()
            return
        if not self.standby and _progress_asked(text, self._helper_name()):
            await self._claude_progress(text)
            return
        if not self.standby and (asked := _helper_asked(text, self._helper_name())) is not None:
            await self._talk_to_helper(text, *asked)
            return
        if not self.standby and (what := _learn_asked(text)) is not None:
            # taken at its word: whatever the classifier guessed, no reasoner
            await self._asked_to_learn(text, what)
            return
        steps = await self._compound(text)
        if steps:
            self._note_path("compound")
            await self._run_steps(steps)
            return
        await self._handle_one(label, text, confidence)

    async def _handle_one(self, label: str, text: str, confidence: float = 1.0) -> None:
        action = _META_ACTIONS.get(label, self._action_for(label))

        if label == UNKNOWN:
            await self._unclear(text)
            return

        if action == "start":
            if self.standby:
                self.standby = False
                await self._speak(self.persona.line("greeting"))
            else:
                await self._speak(self.persona.line("already_awake"))
            return
        if action == "exit":
            await self._enter_standby()
            return
        if action == "shutdown":
            if not self.allow_shutdown:
                log.info("shutdown asked for by voice on a remote brain: standing by instead")
                await self._enter_standby()
                return
            await self._speak(self.persona.line("shutdown"))
            self.running = False
            return

        if self.standby:
            log.info("ignoring %r while in standby", label)
            return

        if action == "none":
            # the persona's own words for it, written in voice ("reply_thanks"),
            # else one of intents.json's replies through the checked rewrite
            voiced = self.persona.line(f"reply_{label}", "")
            if voiced:
                await self._speak(voiced)
                return
            meta = self.intent_meta.get(label)
            reply = random.choice(meta.responses) if meta and meta.responses else ""
            await self._speak(await self._phrase(reply) if reply else "")
            return

        if self._too_unsure_for_meta(label, confidence):
            # A wrong guess here launches a whole multi-turn dialog (or, for
            # revert_skill/remove_skill, rewrites or tears down a skill's live
            # code) — costlier than a wrong guess on an ordinary skill, so a
            # merely-above-"unknown" confidence isn't enough to commit to it.
            log.info(
                "treating low-confidence %s (%.2f < %.2f) as unknown",
                label, confidence, self.config.nlu.meta_action_threshold,
            )
            await self._unclear(text)
            return

        if action in ("teach", "edit_skill"):
            self.state = "acting"
            if self.claude_client is None or not self.claude_client.available:
                await self._speak("I can't learn or change skills right now, sir — no factory available.")
                return
            flow_cls = TeachFlow if action == "teach" else EditSkillFlow
            await self._run_flow(
                flow_cls(
                    ask=self._ask, say=self._speak, registry=self._latest_registry(),
                    busy_names=frozenset(self._jobs),
                )
            )
            return

        if action == "revert_skill":
            # Doesn't touch Claude — it restores already-approved code — so it
            # doesn't need the factory to be available.
            self.state = "acting"
            await self._run_flow(
                RevertSkillFlow(
                    ask=self._ask, say=self._speak, registry=self._latest_registry(),
                    config=self.config, busy_names=frozenset(self._jobs),
                )
            )
            return

        if action == "remove_skill":
            # Also Claude-free — it only quarantines an already-approved skill
            # and retrains without it.
            self.state = "acting"
            await self._run_flow(
                RemoveSkillFlow(
                    ask=self._ask, say=self._speak, registry=self._latest_registry(),
                    busy_names=frozenset(self._jobs),
                )
            )
            return

        if action == "recall_memory":
            await self._recall(text)
            return
        if action == "forget_memory":
            await self._forget()
            return
        if action == "forget_fact":
            await self._forget_fact(text)
            return
        if action == "correction":
            await self._correction(text)
            return
        if action == "learned_today":
            await self._learned_today()
            return
        if action == "undo_change":
            await self._undo_change(confidence)
            return

        if label in _slots.STORING and not _slots.has_lead_in(label, text):
            # "Forget about the park", heard as `remember`: with no "remember
            # that …" to strip, the whole sentence would be stored as a fact.
            log.info("%s without its lead-in (%r): treating it as unclear", label, text)
            await self._unclear(text)
            return

        # a skill
        self.state = "acting"
        self._note_path("direct")
        if self.learning.state.is_disabled(label):
            # M7: a learned skill that kept failing after its repairs
            self._note(skill=label, outcome="error", error="disabled")
            await self._speak(self.persona.line(
                "out_of_order", "That skill is switched off until you look at it, sir."))
            return
        params = await self._fill_missing(label, self._params_for(label, text))
        if params is None:
            return
        self._note(skill=label, params=_loggable(params))
        try:
            line = await asyncio.to_thread(self.registry.dispatch, label, params)
        except Exception as exc:  # noqa: BLE001 - a skill blew up
            if isinstance(exc, KeyError) and not self._registered(label):
                await self._speak(self.persona.line("skill_missing"))
                self._note(outcome="error", error="missing")
                return
            # a KeyError from inside a skill is the skill's own bug, not a
            # missing skill: it is repaired like any other failure
            log.exception("skill %s failed: %s", label, exc)
            self._note(outcome="error", error=f"{type(exc).__name__}: {exc}"[:500])
            self._remember_skill_turn(label)
            await self._speak(self.persona.line("error"))
            await self._after_failure(label, text, params, exc)
            return
        self._note(outcome="ok")
        self._remember_skill_turn(label)
        self._probation_passed_one(label)
        if (
            self._record is not None
            and self._record.get("path") == "direct"
            and self.config.nlu.threshold <= confidence < self.learning.settings.learn_below
            and self._learnable(label)
            # known issue #18: "forget how to flip a coin" ran the coin with
            # remove_skill second — never make that kind of near miss permanent
            and (self._record.get("runner_up") or [None])[0] not in _META_ACTIONS
        ):
            # it ran, but the classifier was unsure: worth learning the words
            # unless the next turn says it was the wrong thing
            self._provisional = {
                "text": self._record["heard"], "label": label, "turn": self._record["id"],
            }
        self.state = "speaking"
        await self._speak(await self._phrase(line, label))

    def _registered(self, label: str) -> bool:
        try:
            return label in self.registry.names()
        except Exception:  # noqa: BLE001 — a fake without a roster
            return False

    def _remember_skill_turn(self, label: str) -> None:
        """The skill that just ran, for a correction in the next turn."""
        if self._record is None:
            return
        self._last_skill = {
            "id": self._record["id"],
            "heard": self._record["heard"],
            "label": label,
            "device": self._record["device"],
            "at": self._clock(),
            "learned": self._record.get("learned"),
        }

    async def _after_failure(self, label: str, heard: str, params: dict, exc: BaseException) -> None:
        """M7 part F: a skill raised. Builtins are written down for a person;
        a learned skill is repaired in the background (``_start_repair``)."""
        try:
            manifest = self._latest_registry().manifest(label)
        except Exception:  # noqa: BLE001 — not a registered skill / a fake
            return
        error = "".join(traceback.format_exception(exc))[-2000:]
        if manifest.origin == "builtin":
            try:
                await asyncio.to_thread(
                    self.learning.state.builtin_failure, label, heard, _loggable(params), error
                )
            except OSError as exc2:
                log.error("could not record the failure of %s: %s", label, exc2)
        if self._on_probation(label) is not None:
            # JARVIS's own rewrite failed in its first uses: the previous
            # version goes back, and that is not rewritten again on top
            await self._revert_self_change(label, reason="failed on probation")
            return
        if manifest.origin in ("learned", "builtin"):
            await self._start_repair(manifest, heard, params, error)

    async def _start_repair(self, manifest, heard: str, params: dict, error: str) -> None:
        """M7 part F: rewrite a learned skill that raised, in the background,
        and keep the result only if the call that failed now works. Past
        ``max_repairs_per_skill_per_day`` the skill is switched off instead,
        and JARVIS says so rather than failing the same way again."""
        s = self.learning.settings
        name = manifest.name
        builtin = manifest.origin == "builtin"
        if (
            not (s.enabled and s.auto_repair)
            or self.claude_client is None
            or not self.claude_client.available
            or self.sandbox is None
            or name in self._jobs
        ):
            return
        if builtin and self.learning.state.repairs_today(name) >= s.max_repairs_per_skill_per_day:
            # a builtin is never switched off: past the cap it is left to a person
            log.warning("%s keeps failing; past today's rewrites, it is left for a person", name)
            return
        if self.learning.state.repairs_today(name) >= s.max_repairs_per_skill_per_day:
            last_line = error.strip().splitlines()[-1] if error.strip() else "it failed"
            self.learning.state.disable(name, last_line)
            self.learning.state.add_event("disabled", name)
            log.warning("%s keeps failing after its repairs: switched off (%s)", name, last_line)
            await self._speak(self.persona.line(
                "skill_disabled", "'{name}' keeps failing, sir. I've switched it off."
            ).replace("{name}", name))
            return
        if builtin:
            current = _flows.override_source_path(name)
            if not current.is_file():
                current = _flows.packaged_source_path(name)
        else:
            current = _flows.learned_source_path(name)
        try:
            source = await asyncio.to_thread(current.read_text, encoding="utf-8")
        except OSError as exc:
            log.error("cannot repair %s: no source (%s)", name, exc)
            return
        self.learning.state.count_repair(name)
        replay = _loggable(params)
        description = (
            f"Repair this skill. Asked {heard!r}, it was called as "
            f"run(ctx, **{replay!r}) and raised:\n{error.strip()}\n"
            "Fix the cause so that this exact call returns a line to speak; "
            "keep everything else it does the same."
        )
        request = LearningRequest(
            versioning="edit",
            name=name,
            spec=SkillSpec(
                name=name,
                description=description,
                examples=list(manifest.examples),
                based_on_version=manifest.version,
            ),
            existing_source=source,
            allow_name=name,
            autonomous=True,
            replay_params=replay,
            utterance=heard,
            override=builtin,
            # the packaged builtin's permissions were granted by its owner
            pre_granted=_packaged_permissions(name) if builtin else frozenset(),
            repo_tests=tests_for_builtin(name) if builtin else (),
            regression_params=self._recent_good_params(name),
        )
        log.info("repairing %s in the background", name)
        await self._start_learning(request, announce=False)

    def _recent_good_params(self, name: str, limit: int = 5) -> tuple[dict, ...]:
        """M8: the params of ``name``'s recent calls that worked, distinct,
        newest first — a rewrite must still handle every one."""
        try:
            records = self.learning.log.records()
        except OSError:
            return ()
        seen: list[dict] = []
        for r in reversed(records):
            if r.get("skill") != name or r.get("outcome") != "ok":
                continue
            params = r.get("params")
            if isinstance(params, dict) and params not in seen:
                seen.append(params)
            if len(seen) >= limit:
                break
        return tuple(seen)

    # -- M8: probation, revert, undo ---------------------------------------------------

    def _on_probation(self, name: str) -> dict | None:
        return next(
            (c for c in reversed(self._self_changes) if c["name"] == name and c["left"] > 0),
            None,
        )

    def _probation_passed_one(self, name: str) -> None:
        change = self._on_probation(name)
        if change is None:
            return
        change["left"] -= 1
        if change["left"] == 0:
            log.info("JARVIS's rewrite of %s passed its probation", name)

    async def _revert_self_change(self, name: str, *, reason: str, undo: bool = False) -> bool:
        """Put back what JARVIS's last rewrite of ``name`` replaced: the
        previous source, or (for a builtin rewritten for the first time) the
        packaged one, by deleting the override. Swapped in at the next safe
        point; the classifier stays (the skill names are the same)."""
        change = next((c for c in reversed(self._self_changes) if c["name"] == name), None)
        if change is None:
            return False
        self._self_changes.remove(change)
        path = (
            _flows.override_source_path(name) if change["override"]
            else _flows.learned_source_path(name)
        )
        try:
            if change["previous"] is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(change["previous"], encoding="utf-8")
        except OSError as exc:
            log.error("could not put back %s: %s", name, exc)
            return False
        registry = self._latest_registry().rebuilt()
        nlu = self._staged[0] if self._staged is not None else self.nlu
        self._staged = (nlu, registry)
        log.warning("put back the previous %s (%s)", name, reason)
        if change["override"]:
            restored = change["previous"]
            if restored is None:
                try:
                    restored = _flows.packaged_source_path(name).read_text(encoding="utf-8")
                except OSError:
                    restored = None
            if restored is not None:
                self._publish(name, restored, f"JARVIS put back the previous {name} ({reason})")
        try:
            self.learning.state.add_event("reverted", name.replace("_", " "))
        except OSError:
            pass
        if not undo:
            self._queue_notice(
                f"My rewrite of '{name}' failed, sir, so I've put back the previous version."
            )
        return True

    def _publish(self, name: str, source: str, message: str) -> None:
        """M8: commit a builtin's source as JARVIS now runs it to its own
        branch, in the background. Without a token it is only logged."""
        if not self.publisher.available:
            log.info("not publishing %s: no JARVIS_GITHUB_TOKEN", name)
            return
        path = f"jarvis/skills/builtin/{name}.py"

        async def push() -> None:
            sha = await run_detached(self.publisher.publish, path, source, message, name="publish")
            if sha is None:
                self.learning.state.add_event("unpublished", name.replace("_", " "))

        task = asyncio.ensure_future(push())
        self._publishing.add(task)
        task.add_done_callback(self._publishing.discard)

    async def _publishing_done(self) -> None:
        """Wait for background publishes (tests, shutdown)."""
        if self._publishing:
            await asyncio.gather(*list(self._publishing), return_exceptions=True)

    async def _undo_change(self, confidence: float = 1.0) -> None:
        """"Undo that": the most recent rewrite JARVIS made of its own skills.
        Not a guarded action — it only ever puts back a version that ran
        before — but when the classifier is unsure it asks first ("Undo
        that." scored 0.59 in the dry run, just under the guard). A phrasing
        learned in the last half hour, after any rewrite, is unlearned
        instead."""
        learned = self._last_learned
        newest_change = self._self_changes[-1].get("at", 0.0) if self._self_changes else None
        if learned is not None and self._clock() - learned[0] < _UNDO_LEARNED_S \
                and (newest_change is None or learned[0] >= newest_change):
            await self._unlearn(learned[1])
            return
        if not self._self_changes:
            await self._speak(self.persona.line(
                "nothing_to_undo", "There is nothing of mine to undo, sir."))
            return
        name = self._self_changes[-1]["name"]
        if confidence < self.config.nlu.meta_action_threshold:
            ask = self.persona.line("undo_confirm", "Shall I put back the previous '{name}', sir?")
            if not await self._confirmed(ask.replace("{name}", name)):
                await self._speak(self.persona.line("forget_kept", "Very well, sir. I shall keep it."))
                return
        if await self._revert_self_change(name, reason="the owner said undo", undo=True):
            # the owner rejected that rewrite: none on top of it today
            s = self.learning.settings
            while self.learning.state.repairs_today(name) < s.max_repairs_per_skill_per_day:
                self.learning.state.count_repair(name)
            await self._speak(f"Undone, sir: '{name}' is back as it was.")
        else:
            await self._speak(self.persona.line("error"))

    async def _unlearn(self, phrasing_id: str) -> None:
        """Take back the phrasing just learned, never learn it again, and
        retrain without it in the background."""
        self._last_learned = None
        try:
            gone = self.learning.phrasings.remove(phrasing_id, reason="the owner said undo")
        except OSError as exc:
            log.error("could not unlearn %s: %s", phrasing_id, exc)
            gone = None
        if gone is None:
            await self._speak(self.persona.line("nothing_to_undo", "There is nothing of mine to undo, sir."))
            return
        self._own_phrasings.discard(phrasing_id)
        log.info("unlearned: %r -> %s (the owner said undo)", gone.text, gone.label)
        try:
            self.learning.state.add_event("unlearned", f"'{gone.text}' no longer means {self._meaning(gone.label)}")
        except OSError:
            pass
        line = self.persona.line("unlearned", "Very well, sir. I've forgotten that '{text}' means {meaning}.")
        await self._speak(line.replace("{text}", gone.text).replace("{meaning}", self._meaning(gone.label)))
        if self._phrasing_task is None and not self._jobs:
            self._phrasing_task = asyncio.ensure_future(self._retrain_phrasings())

    # -- M7 part E: learning what nothing fits -------------------------------------------

    async def _asked_to_learn(self, text: str, what: str) -> None:
        """"Learn how to X": X done at once if it is a skill already, else
        built in the background like a skill JARVIS chose to build itself —
        kept without asking — except that being asked overrides
        ``auto_build`` and needs no reasoner."""
        known = await self._known_skill(what)
        if known is not None:
            label, confidence = known
            log.info("asked to learn %r, which is %s already", what, label)
            await self._speak(self.persona.line("already_known", "I can do that already, sir."))
            await self._handle_one(label, what, confidence)
            return
        if self.claude_client is None or not self.claude_client.available or self.sandbox is None:
            self._note_path("build")
            self._note(outcome="declined")
            await self._speak("I can't learn or change skills right now, sir — no factory available.")
            return
        thought = _reasoning.Thought(learn=what)
        await self._learn_capability(text, thought, asked=True)

    async def _known_skill(self, what: str) -> tuple[str, float] | None:
        """``what`` is a skill JARVIS has, confidently enough to just do it."""
        explain = getattr(self.nlu, "explain", None)
        if not callable(explain):
            return None
        try:
            p = await asyncio.to_thread(explain, what)
        except Exception:  # noqa: BLE001 — the model is busy: learning it is the safe side
            return None
        label = p.label
        if label == UNKNOWN or label in _META_ACTIONS or label not in self._latest_registry():
            return None
        if p.confidence < _KNOWN_CONFIDENCE or p.similarity < _KNOWN_SIMILARITY:
            return None
        return label, p.confidence

    async def _learn_capability(self, text: str, thought, *, asked: bool = False) -> None:
        """The reasoner says this is a request for something JARVIS cannot do
        yet: have the factory build it, in the background, and keep it without
        asking. Capped per day, never the same request twice in a day, and a
        permission beyond pure/notify still waits for a yes (unless
        ``[learning] auto_permissions``)."""
        s = self.learning.settings
        self._note_path("build")
        if not s.enabled:
            # it understood: say why nothing happens, not "didn't catch that"
            self._note(outcome="declined")
            await self._speak(self.persona.line(
                "learning_off", "Learning is switched off on this brain, sir."))
            return
        if (
            (not s.auto_build and not asked)
            or self.claude_client is None
            or not self.claude_client.available
            or self.sandbox is None
        ):
            self._note(outcome="declined")
            await self._speak(self.persona.line("unknown"))
            return
        description = _as_used(thought.learn)
        for earlier in self.learning.state.requests_today():
            if await self._same_request(text, description, earlier):
                self._note(outcome="declined", skill=earlier["name"])
                if earlier["status"] == "cannot" and self.handover is not None:
                    # the factory could not; the owner may want Edith after all
                    # (2026-12-24: "I could not learn that earlier today")
                    again = LearningRequest(
                        versioning="new", name=earlier["name"],
                        spec=SkillSpec(name=earlier["name"], description=earlier["description"],
                                       examples=[_as_used(text), earlier["description"]]),
                        autonomous=True, utterance=text,
                    )
                    await self._speak(self.persona.line(
                        "learn_cannot_earlier", "I couldn't build that myself earlier, sir."))
                    self._offer_handover(again, earlier.get("reason", ""), self._listening_device())
                    return
                key = {"building": "already_learning", "failed": "learn_failed_today"}.get(
                    earlier["status"], "unknown"
                )
                await self._speak(self.persona.line(key))
                return
        if self.learning.state.builds_today() >= s.max_builds_per_day:
            self._note(outcome="declined")
            await self._speak(self.persona.line(
                "learn_limit", "I've done all the learning I may today, sir."))
            return
        name = self._new_skill_name(description)
        examples: list[str] = []
        earlier = (self._retry["prev"].get("heard", ""),) if self._retry is not None else ()
        for example in map(_as_used, (text, *earlier, *thought.examples, description)):
            if example and not any(same_text(example, e) for e in examples):
                examples.append(example)
        self.learning.state.count_build()
        self.learning.state.add_request(text, description, name=name, status="building")
        self._note(skill=name)
        if asked:
            log.info("learning %s, as asked: %r", name, description)
            line = self.persona.line("learning_asked", "Very well, sir. I shall learn to {what}.")
            await self._speak(line.replace("{what}", _yours(description)))
        else:
            log.info("learning %s by itself: %r", name, description)
            await self._speak(self.persona.line(
                "learning_it", "I can't do that yet, sir. I'll learn it."))
        await self._start_learning(
            LearningRequest(
                versioning="new",
                name=name,
                spec=SkillSpec(name=name, description=description, examples=examples),
                autonomous=True,
                utterance=text,
            ),
            announce=False,
        )

    async def _same_request(self, text: str, description: str, earlier: dict) -> bool:
        if same_text(text, earlier.get("text", "")) or same_text(
            description, earlier.get("description", "")
        ):
            return True
        embed = getattr(self.nlu, "embed", None)
        if not callable(embed):
            return False
        try:
            a, b = await asyncio.to_thread(lambda: (embed(text), embed(earlier.get("text", ""))))
        except Exception:  # noqa: BLE001 — a fake, or the model is busy
            return False
        return float(a @ b) >= _SAME_REQUEST

    def _new_skill_name(self, description: str) -> str:
        base = "_".join(_flows._slugify(description).split("_")[:4]).strip("_") or "new_skill"
        if base[0].isdigit():
            base = f"_{base}"
        taken = set(self._latest_registry().names()) | set(self._jobs)
        name, n = base, 2
        while name in taken:
            name, n = f"{base}_{n}", n + 1
        return name

    # -- M4: misheard-command reasoning ---------------------------------------

    async def _unclear(self, text: str) -> None:
        """The NLU gave up on ``text``. Before saying so:

        1. M4 — is it a mishearing of something JARVIS knows? One guess, one
           confirmation; a "no" gets the plain line, not a second guess.
        2. M4.5 — otherwise, what does the speaker want? The reasoner may
           re-say it as commands (confirmed, then run in order) or answer it.

        Nothing the reasoner said is acted on before a spoken yes, and every
        command goes through the normal path."""
        confirm = self.persona.line("did_you_mean", "Did you mean '{guess}'?")

        corrected = await self._reason_about_unclear(text)
        if self._interrupted():
            print("  (cancelled thinking — still listening)", flush=True)
            return
        if corrected is _FAILED:
            # the reasoner did not answer in time: not a second, longer wait —
            # but the classifier's own near miss costs nothing to offer
            if not await self._offer_near_miss(text, confirm):
                self._note_path("unknown")
                await self._speak(self.persona.line("unknown"))
            return
        if corrected is not None:
            guess, label, confidence = corrected
            self._note_path("mishear")
            if await self._confirmed(confirm.replace("{guess}", guess)):
                # M7: the words that were heard mean what was confirmed
                self._learn_phrasing(text, label, "mishear")
                self._learn_retried(label, "retry")
                await self.handle(label, guess, confidence)
            else:
                self._note(outcome="declined")
                await self._speak(self.persona.line("unknown"))
            return

        thought = await self._think(text)
        if self._interrupted():
            print("  (cancelled thinking — still listening)", flush=True)
            return
        if isinstance(thought, _reasoning.Thought):
            await self._learn_capability(text, thought)
            return
        if isinstance(thought, str):
            # already in the persona's voice: its character was in the prompt
            self._note_path("answer")
            await self._speak(thought)
            return
        if thought:
            self._note_path("plan")
            said = ", then ".join(step for step, _label, _confidence in thought)
            if await self._confirmed(confirm.replace("{guess}", said)):
                if len(thought) == 1:
                    # one command: the heard words mean it. Several mean no one label.
                    self._learn_phrasing(text, thought[0][1], "plan")
                    self._learn_retried(thought[0][1], "retry")
                await self._run_steps(thought)
                return
            self._note(outcome="declined")
            await self._speak(self.persona.line("unknown"))
            return
        if await self._offer_near_miss(text, confirm):
            return
        if self._retry is not None and self.learning.settings.enabled:
            # asked twice, and nothing JARVIS has fits: that is a capability
            # to learn, with both wordings as its examples
            await self._learn_capability(
                text, _reasoning.Thought(learn=f"answer: {text.strip(' ?.!')}")
            )
            return
        self._note_path("unknown")
        await self._speak(self.persona.line("unknown"))

    async def _offer_near_miss(self, text: str, confirm: str) -> bool:
        """M7: with no reasoner (or none that helped), the classifier's own
        best guess, when it fell just short of ``nlu.threshold``: "Did you mean
        'flip a coin'?" A yes runs that skill on the words that were said and
        learns them. ``True`` when the question was asked."""
        margin = self.learning.settings.confirm_margin
        explain = getattr(self.nlu, "explain", None)
        if margin <= 0 or not callable(explain) or not text.strip():
            return False
        p = await asyncio.to_thread(explain, text)
        if not p.ranking or p.similarity < self.config.nlu.similarity_floor:
            return False
        ranking = [(l, c) for l, c in p.ranking if not self._avoided(l)]
        if not ranking:
            return False
        label, confidence = ranking[0]
        if (
            confidence < self.config.nlu.threshold - margin
            or not self._chainable(label)
            or label in _DICTATION
        ):
            return False
        try:
            examples = self._latest_registry().manifest(label).examples
        except Exception:  # noqa: BLE001
            examples = []
        offered = examples[0] if examples else label.replace("_", " ")
        self._note_path("confirmed")
        if not await self._confirmed(confirm.replace("{guess}", offered.rstrip(" .?!"))):
            self._note(outcome="declined")
            await self._speak(self.persona.line("unknown"))
            return True
        self._learn_phrasing(text, label, "confirmed")
        self._learn_retried(label, "retry")
        await self._handle_one(label, text, confidence)
        return True

    # -- M7: learning phrasings ------------------------------------------------------

    def _learnable(self, label: str) -> bool:
        """May the words for ``label`` be learned from use? Skills only: never
        a session or meta action — above all not a guarded one, which a
        learned phrasing would make easier to set off by mistake — and not
        dictation, whose words are the content, not the command."""
        if label == UNKNOWN or label in _META_ACTIONS or label in _DICTATION:
            return False
        if label in _slots.STORING:
            return False
        try:
            return label in self._latest_registry().names()
        except Exception:  # noqa: BLE001
            return False

    def _learn_phrasing(self, text: str, label: str, why: str):
        """``text`` means ``label``: kept for the next retrain. The phrasing,
        or ``None`` when learning is off, the label may not be learned, or it
        is known (or was undone) already."""
        if not self.learning.settings.enabled or not self._learnable(label):
            return None
        turn = self._record["id"] if self._record is not None else None
        try:
            phrasing = self.learning.phrasings.add(text, label, why=why, turn=turn)
        except OSError as exc:
            log.error("could not keep the phrasing %r: %s", text, exc)
            return None
        if phrasing is None:
            return None
        self._own_phrasings.add(phrasing.id)
        self._last_learned = (self._clock(), phrasing.id)
        self._note(learned=phrasing.id)
        if self._last_skill is not None and self._last_skill["id"] == turn:
            self._last_skill["learned"] = phrasing.id
        self._phrasings_added_at = self._clock()
        log.info("learned: %r means %s (%s)", text, label, why)
        print(f'  learned : "{text}" -> {label} ({why})')
        try:
            self.learning.state.add_event("phrasing", f"'{phrasing.text}' means {self._meaning(label)}")
        except OSError:
            pass
        return phrasing

    def _commit_provisional(self) -> None:
        """The unsure turn was not corrected: learn its words now."""
        provisional, self._provisional = self._provisional, None
        if provisional is None:
            return
        record, self._record = self._record, None  # not this turn's line
        try:
            phrasing = self._learn_phrasing(provisional["text"], provisional["label"], "unsure")
        finally:
            self._record = record
        if phrasing is not None and self._last_skill is not None:
            if self._last_skill["id"] == provisional["turn"]:
                self._last_skill["learned"] = phrasing.id

    def _corpus(self, manifests):
        """Every retrain's corpus: seeds, the skills' examples, the learned
        phrasings and Edith's applied lessons and unlearnings. A retrain that
        left any out would unlearn them."""
        try:
            learned = self.learning.phrasings.examples()
        except OSError as exc:
            log.error("could not read the learned phrasings: %s", exc)
            learned = []
        mentor = getattr(self.learning, "mentor", None)
        return build_corpus(manifests=manifests, learned=learned,
                            mentor=mentor.lessons() if mentor else (),
                            unlearned=mentor.unlearned() if mentor else ())

    def _phrasings_due(self) -> bool:
        """Time to retrain on what was learned: enough phrasings waiting, or
        one waiting long enough — and nothing else retraining or staged."""
        s = self.learning.settings
        if (
            not s.enabled
            or self._phrasing_task is not None
            or self._jobs
            or self._staged is not None
        ):
            return False
        try:
            pending = len(self._own_pending())
        except OSError:
            return False
        if not pending:
            return False
        if pending >= s.retrain_after:
            return True
        return self._clock() - self._phrasings_added_at >= s.retrain_idle_s

    def _own_pending(self):
        """Phrasings this brain learned that are not in a swapped-in model yet."""
        return [p for p in self.learning.phrasings.pending() if p.id in self._own_phrasings]

    def _maybe_retrain_phrasings(self) -> None:
        if self._phrasings_due():
            self._phrasing_task = asyncio.ensure_future(self._retrain_phrasings())

    async def _retrain_phrasings(self) -> None:
        """Retrain with the learned phrasings, in the worker; keep the model
        only if it does no worse than the live one on the regression probes;
        stage it for the merge gate. Never raises into the loop."""
        try:
            batch = self._own_pending()
            registry = self._latest_registry()
            examples = self._corpus(registry.manifests())
            print(f"  (retraining with {len(batch)} learned phrasing(s))", flush=True)
            kind, payload = await self._train_and_load(examples)
            if kind != "ok":
                log.error("phrasing retrain failed: %s", payload)
                self._phrasings_added_at = self._clock()  # try again later
                return
            train_result, classifier = payload
            kept = await asyncio.to_thread(self._regression_gate, self.nlu, classifier)
            if not kept or self._staged is not None or self._jobs:
                self._discard_unused_version(train_result)
                _close(classifier)
                if not kept:
                    gone = self.learning.phrasings.quarantine([p.id for p in batch])
                    log.warning(
                        "phrasing retrain got worse; set aside: %s",
                        ", ".join(f"{p.text!r} -> {p.label}" for p in gone),
                    )
                    self.learning.state.add_event(
                        "quarantine", f"{len(gone)} phrasing(s) made recognition worse"
                    )
                else:
                    self._phrasings_added_at = self._clock()  # a job got in first
                return
            self.learning.phrasings.mark_trained([p.id for p in batch])
            self._staged = (classifier, registry)
            if batch and self.learning.settings.announce == "idle":
                self._queue_announcement(self._learned_line(batch))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — learning must never take the loop down
            log.exception("phrasing retrain crashed")
            self._phrasings_added_at = self._clock()
        finally:
            self._phrasing_task = None

    def _learned_line(self, batch) -> str:
        if len(batch) == 1:
            p = batch[0]
            line = self.persona.line(
                "learned_phrasing", "I've learned that '{text}' means {meaning}, sir."
            )
            return line.replace("{text}", p.text).replace("{meaning}", self._meaning(p.label))
        line = self.persona.line(
            "learned_phrasings", "I've learned {n} new ways of putting things, sir."
        )
        return line.replace("{n}", str(len(batch)))

    def _meaning(self, label: str) -> str:
        """What a skill is, said: "the lights". Not its first example, which
        for "Turn on the vent room light" said "turn off all my home
        assistant lights" (2026-12-30)."""
        return "the " + label.replace("_", " ")

    def _regression_gate(self, old, new) -> bool:
        """Blocking: does ``new`` get at least as many of the probes right as
        ``old``? The probes are the seed self-check phrases plus recent turns
        that ran a skill directly, surely and without error — what JARVIS
        already understands must not be unlearned by what it just learned."""
        probes = list(_SELF_CHECK_SEED_PROBES)
        seen = {text for text, _ in probes}
        try:
            records = self.learning.log.records()
        except OSError:
            records = []
        for r in reversed(records):
            if len(probes) >= _MAX_REGRESSION_PROBES:
                break
            if (
                r.get("path") == "direct"
                and r.get("outcome") == "ok"
                and r.get("skill")
                and float(r.get("confidence", 0)) >= self.learning.settings.learn_below
                and r.get("heard") not in seen
            ):
                probes.append((r["heard"], r["skill"]))
                seen.add(r["heard"])
        old_ok = sum(old.predict(text)[0] == label for text, label in probes)
        new_ok = sum(new.predict(text)[0] == label for text, label in probes)
        if new_ok < old_ok:
            log.warning("regression gate: %d/%d right before, %d after", old_ok, len(probes), new_ok)
            return False
        return True

    # -- M7: corrections ---------------------------------------------------------------

    async def _correction(self, text: str) -> None:
        """"No, I meant …" just after a skill ran: undo what that turn taught,
        learn its words as what was meant, and do that instead."""
        last = self._last_skill
        window = self.learning.settings.correction_window_s
        self._note_path("correction")
        if (
            last is None
            or last["device"] != self._device()
            or self._clock() - last["at"] > window
        ):
            self._note(outcome="declined")
            await self._speak(self.persona.line(
                "nothing_to_correct", "There's nothing for me to correct, sir."))
            return
        self._last_skill = None
        self._note(corrects=last["id"])
        if self._on_probation(last["label"]) is not None:
            await self._revert_self_change(last["label"], reason="corrected on probation")
        if self._provisional is not None and self._provisional["turn"] == last["id"]:
            self._provisional = None
        if last.get("learned"):
            try:
                self.learning.phrasings.remove(last["learned"], reason="corrected")
            except OSError as exc:
                log.error("could not undo phrasing %s: %s", last["learned"], exc)

        found = _MEANT.search(text)
        meant = found.group(1).strip(" .!?,") if found else ""
        if not meant:
            meant = (await self._ask(self.persona.line(
                "what_did_you_mean", "What did you mean, sir?"))).strip(" .!?,")
        if not meant:
            await self._speak(self.persona.line("unknown"))
            return
        label, confidence = await asyncio.to_thread(self.nlu.predict, meant)
        print(f'  meant   : "{meant}" -> {label} ({confidence:.2f})')
        if label == UNKNOWN or label == last["label"] or not self._learnable(label):
            await self._speak(self.persona.line("unknown"))
            return
        try:
            self.learning.state.confusion(last["label"], label)
            self.learning.state.add_event(
                "correction",
                f"'{last['heard']}' means {self._meaning(label)}, not {self._meaning(last['label'])}",
            )
        except OSError:
            pass
        learned = None
        if not _mishear.same_words(last["heard"], meant):
            learned = self._learn_phrasing(last["heard"], label, "correction")
        await self._handle_one(label, meant, confidence)
        if self._last_skill is not None and self._last_skill["id"] == (self._record or {}).get("id"):
            # a correction of this correction is about the words first said
            self._last_skill["heard"] = last["heard"]
            self._last_skill["learned"] = learned.id if learned else None

    async def _learned_today(self) -> None:
        """"What have you learned today?" — from the learning's own events."""
        try:
            events = self.learning.state.events(since=_dt.date.today())
        except OSError:
            events = []
        if not events:
            await self._speak(self.persona.line("nothing_learned", "Nothing new today, sir."))
            return
        by_kind: dict[str, list[str]] = {}
        for e in events:
            texts = by_kind.setdefault(e["kind"], [])
            if e["kind"] in ("rewrite", "reverted", "repair", "skill") and e["text"] in texts:
                continue  # a name once, however often
            texts.append(e["text"])
        parts = []
        if by_kind.get("phrasing"):
            shown = by_kind["phrasing"][-3:]
            parts.append("that " + "; that ".join(shown))
            if len(by_kind["phrasing"]) > len(shown):
                parts.append(f"{len(by_kind['phrasing']) - len(shown)} more phrasings")
        if by_kind.get("skill"):
            parts.append("new skills: " + ", ".join(by_kind["skill"]))
        if by_kind.get("repair"):
            parts.append("repairs to " + ", ".join(by_kind["repair"]))
        if by_kind.get("rewrite"):
            parts.append("I rewrote " + ", ".join(by_kind["rewrite"]))
        if by_kind.get("reverted"):
            parts.append("I put back " + ", ".join(by_kind["reverted"]))
        if by_kind.get("correction"):
            parts.append(f"{len(by_kind['correction'])} correction(s) from you")
        if not parts:
            await self._speak(self.persona.line("nothing_learned", "Nothing new today, sir."))
            return
        # the speaker's own words: spoken as they are, not rephrased
        await self._speak("Today I learned " + "; ".join(parts) + ".")

    async def _reason_about_unclear(self, text: str):
        """The reasoner's single best guess at the command that was actually
        said, as ``(corrected text, label, confidence)`` — the label and
        confidence being the real classifier's verdict on the corrected text,
        not anything the reasoner said. ``None`` when there is no reasoner,
        it finds nothing plausible, or its guess is not a command JARVIS
        would act on anyway; ``_FAILED`` when it was asked and did not answer
        (down, or past ``guess_timeout_s``)."""
        reasoner = self.reasoner
        if (
            reasoner is None
            or not reasoner.available
            or not self.config.reasoner.correct_misheard
            or not text.strip()
        ):
            return None
        self.state = "thinking"
        known = _mishear.vocabulary(self.registry.manifests(), self.intent_meta)
        # Its own thread rather than `asyncio.to_thread`: it is gone when the
        # guess is, so the thread count is back at its baseline after the
        # turn, and a slow Ollama never holds up shutdown. (The loop's
        # executor grows a worker whenever a call is followed at once by
        # another, which is exactly what guess-then-speak is.)
        try:
            found = await run_detached(self._guess, text, known, name="mishear-guess")
        except Exception as exc:  # noqa: BLE001 - degradation is the point
            log.warning("mishearing guess failed, treating as unknown: %s", exc)
            return _FAILED
        if found is None:
            return None
        guess, label, confidence = found
        print(f'  guess   : "{guess}"   -> {label} ({confidence:.2f})')
        # Not worth a question unless the answer leads somewhere: the guess
        # has to be something the classifier itself recognises.
        if label == UNKNOWN or self._too_unsure_for_meta(label, confidence):
            log.info("guess %r is no clearer to the NLU (%s %.2f)", guess, label, confidence)
            return None
        if self._avoided(label):
            log.info("guess %r is what already answered wrongly (%s)", guess, label)
            return None
        return found

    def _guess(self, text: str, known: list[str]) -> tuple[str, str, float] | None:
        """Blocking half of :meth:`_reason_about_unclear`: ask the reasoner,
        keep only a reply that could be a mishearing of ``text``, and have
        the classifier say what that corrected phrase is."""
        reply = self.reasoner.generate(
            _mishear.SYSTEM,
            _mishear.build_prompt(text, known),
            temperature=0.0,
            timeout=self.config.reasoner.guess_timeout_s,
        )
        guess = _mishear.parse_guess(reply, text)
        if guess is None:
            log.info("no plausible mishearing for %r (reasoner said %r)", text, reply)
            return None
        if _mishear.soundalike(guess, text) < _mishear.MIN_SOUNDALIKE:
            log.info("guess %r sounds too little like %r to be a mishearing", guess, text)
            return None
        label, confidence = self.nlu.predict(guess)
        return guess, label, confidence

    def _too_unsure_for_meta(self, label: str, confidence: float) -> bool:
        action = _META_ACTIONS.get(label, self._action_for(label))
        return (
            action in _GUARDED_ACTIONS
            and confidence < self.config.nlu.meta_action_threshold
        )

    # -- M4.5: planning and answering -------------------------------------------

    async def _think(self, text: str) -> str | list[tuple[str, str, float]] | None:
        """What the reasoner makes of a turn that is neither a command nor a
        mishearing of one: an **answer** to speak (a ``str``), or the request
        re-said as **commands** — ``(text, label, confidence)`` each, the
        label and confidence being the real classifier's — or ``None``.

        A plan is all or nothing: one step the NLU does not recognise, or a
        chain with anything but skills in it, and there is no plan."""
        reasoner, options = self.reasoner, self.config.reasoner
        if (
            reasoner is None
            or not reasoner.available
            or not (options.answer_questions or options.plan_commands)
            or not text.strip()
        ):
            return None
        self.state = "thinking"
        memory = self.memory.device()
        character = getattr(self.persona, "character", None)
        system = _reasoning.system(character() if callable(character) else "")
        prompt = _reasoning.build_prompt(
            text,
            _mishear.vocabulary(self.registry.manifests(), self.intent_meta),
            memory.facts(),
            memory.turns(),
            self._now(),
            retry=(
                (self._retry["prev"].get("heard", ""), self._retry["prev"].get("said", ""))
                if self._retry is not None else None
            ),
        )
        try:  # its own thread, for the reasons `_reason_about_unclear` gives
            found = await run_detached(self._reason, system, prompt, name="reason")
        except Exception as exc:  # noqa: BLE001 - degradation is the point
            log.warning("reasoning failed, treating as unknown: %s", exc)
            return None
        if found is None:
            return None

        if isinstance(found, _reasoning.Thought):
            print(f'  learn   : "{found.learn}"')
            return found

        if isinstance(found, str):
            if not options.answer_questions:
                return None
            print("  answer  : (the reasoner's own)")
            return found

        print("  plan    : " + " · ".join(f'"{t}" -> {lbl} ({c:.2f})' for t, lbl, c in found))
        if not options.plan_commands:
            return None
        # the same command twice is one command ("fetch the power log, then
        # get the power data from the watch" — the watch, 2026-10-03)
        seen_labels: set[str] = set()
        deduped = []
        for step in found:
            if step[1] == UNKNOWN or step[1] not in seen_labels:
                deduped.append(step)
                seen_labels.add(step[1])
        found = deduped
        if len(found) == 1 and found[0][1] == UNKNOWN:
            # M7: a small model asked for something nothing does often re-says
            # it as a "command" instead of answering "learn" (qwen3:8b, "roll a
            # twenty sided die"). One step no command knows is a capability.
            print(f'  learn   : "{found[0][0]}" (a plan nothing knows)')
            return _reasoning.Thought(learn=found[0][0])
        for step, label, confidence in found:
            if self._avoided(label):
                log.info("plan dropped: %r is what already answered wrongly (%s)", step, label)
                return None
            if label == UNKNOWN or self._too_unsure_for_meta(label, confidence):
                log.info("plan dropped: %r is no clearer to the NLU (%s %.2f)", step, label, confidence)
                return None
        if len(found) > 1 and not all(self._chainable(label) for _s, label, _c in found):
            log.info("plan dropped: a chain may only contain skills")
            return None
        if len(found) == 1 and _mishear.same_words(found[0][0], text):
            return None  # it only repeated what was heard
        return found

    def _now(self) -> _dt.datetime:
        """Now, where the speaker is (``[general] timezone``), not the server."""
        return _clock.local(self.config, self._clock_now())

    def _reason(self, system: str, prompt: str) -> str | list[tuple[str, str, float]] | None:
        """Blocking half of :meth:`_think`: ask, parse, and have the
        classifier say what each planned command is."""
        reply = self.reasoner.generate(
            system,
            prompt,
            temperature=0.2,
            timeout=self.config.reasoner.reason_timeout_s,
            format="json",
        )
        thought = _reasoning.parse(reply)
        if thought is None:
            log.info("the reasoner had nothing for it (said %r)", reply)
            return None
        if thought.answer:
            return thought.answer
        if thought.learn:
            return thought  # M7: a capability to learn, not a command
        return [(step, *self.nlu.predict(step)) for step in thought.commands]

    # -- M4.5: several commands in one turn --------------------------------------

    def _chainable(self, label: str) -> bool:
        """May ``label`` be one step of several? Skills only — no dialog, no
        session action, no dictation."""
        if label in _META_ACTIONS or label in _DICTATION:
            return False
        try:
            return label in self.registry.names()
        except Exception:  # noqa: BLE001 — a fake without a roster
            return False

    async def _compound(self, text: str) -> list[tuple[str, str, float]] | None:
        """``text`` as several commands — ``(clause, label, confidence)`` each
        — when it is a sentence joined by "and" / "then" / a comma and every
        clause is, on its own, a different skill the classifier is sure of.
        These are the speaker's own words classified by the real NLU: nothing
        is guessed, so nothing is asked."""
        if self.standby or not self.config.nlu.compound:
            return None
        clauses = _compound.split(text)
        if not clauses:
            return None
        # its own thread, not the loop's executor: classify-then-dispatch is
        # the back-to-back pair that makes the executor grow a worker
        verdicts = await run_detached(self._classify_clauses, clauses, name="compound")
        previous = None
        for _clause, label, confidence, similarity in verdicts:
            if (
                label == previous
                or not self._chainable(label)
                or confidence < _compound.MIN_CONFIDENCE
                or similarity < _compound.MIN_SIMILARITY
            ):
                return None
            previous = label
        return [(clause, label, confidence) for clause, label, confidence, _sim in verdicts]

    def _classify_clauses(self, clauses: list[str]) -> list[tuple[str, str, float, float]]:
        explain = getattr(self.nlu, "explain", None)
        out = []
        for clause in clauses:
            if callable(explain):
                p = explain(clause)
                out.append((clause, p.label, p.confidence, p.similarity))
            else:
                label, confidence = self.nlu.predict(clause)
                out.append((clause, label, confidence, 1.0))
        return out

    async def _run_steps(self, steps: list[tuple[str, str, float]]) -> None:
        """Run commands in order, each through the normal single-command
        path, so each fills its own slots and speaks its own line."""
        print("  steps   : " + " · ".join(f'"{t}" -> {lbl} ({c:.2f})' for t, lbl, c in steps))
        for n, (step, label, confidence) in enumerate(steps):
            if n and self._interrupted():
                print("  (cancelled — the rest is dropped)", flush=True)
                return
            await self._handle_one(label, step, confidence)

    # -- M4.5: what this device was asked to remember -----------------------------

    async def _recall(self, text: str = "") -> None:
        """"What do you remember?" — and "what should I remember today?",
        "what are the to-dos for today?": with "today" in it, what was
        remembered today; everything when nothing was."""
        entries = self.memory.device().entries()
        if not entries:
            await self._speak(self.persona.line(
                "nothing_remembered", "You haven't asked me to remember anything."))
            return
        facts = [t for t, _when in entries]
        lead = "You asked me to remember: "
        if re.search(r"\btoday\b", text, re.IGNORECASE):
            today = _dt.date.today().isoformat()
            todays = [t for t, when in entries if when.startswith(today)]
            if todays:
                facts, lead = todays, "Today you asked me to remember: "
            else:
                lead = "Nothing from today. Before that you asked me to remember: "
        shown = facts[-_RECALL_SPOKEN:]
        line = lead + "; ".join(f.rstrip(" .") for f in shown) + "."
        if len(facts) > len(shown):
            line += f" And {len(facts) - len(shown)} more before that."
        # spoken as it is, not rephrased: these are the speaker's own words
        await self._speak(line)

    async def _forget_fact(self, text: str) -> None:
        """"Forget about the park": this device's facts that match, offered in
        one question, and on a clear yes taken out of everything that holds
        them — the device's memory, the knowledge base (its own facts only,
        by id) and, for a note, both notes files."""
        if not _slots.has_lead_in("forget_fact", text):
            # "stop", heard as forget_fact: there is nothing to look for
            await self._unclear(text)
            return
        query = _slots.extract("forget_fact", text).get("query", "")
        memory = self.memory.device()
        embed = getattr(self.nlu, "embed", None)
        found = await asyncio.to_thread(
            _forgetting.select, query, memory.entries(),
            today=_dt.date.today().isoformat(), embed=embed if callable(embed) else None,
        )
        if not found:
            await self._speak(self.persona.line(
                "nothing_to_forget", "I have nothing like that to forget."))
            return
        prompt = self.persona.line("forget_fact_confirm", "Forget '{facts}'?")
        if not await self._confirmed(prompt.replace("{facts}", "; ".join(found))):
            await self._speak(self.persona.line("forget_kept", "I'll keep it."))
            return
        try:
            refs = await asyncio.to_thread(self._forget_found, memory, found)
            memory.forget_facts(found, refs)
        except Exception as exc:  # noqa: BLE001 — part of it may remain: say so
            log.error("could not forget %r for %s: %s", found, memory.device, exc)
            await self._speak(self.persona.line("error"))
            return
        await self._speak(self.persona.line("forgotten", "Forgotten."))

    def _forget_found(self, memory, found: list[str]) -> list[str]:
        """Blocking half of :meth:`_forget_fact`: out of the knowledge base and
        the notes files. Returns the knowledge refs that went."""
        gone: list[str] = []
        if self.knowledge is not None:
            texts = self.knowledge.store.fact_texts(memory.knowledge_refs())
            for ref, fact in texts.items():
                if any(same_text(fact, f) for f in found):
                    self.knowledge.store.remove_source(ref)
                    gone.append(ref)
            mirror = self.knowledge.docs_dir / _note_skill.MIRROR_FILE
            if mirror.is_file() and _drop_paragraphs(mirror, found):
                self.knowledge.index_file(mirror)
        if self._notes_file.is_file():
            _drop_note_lines(self._notes_file, found)
        return gone

    def _forget_in_knowledge(self, refs: list[str]) -> None:
        for ref in refs:
            self.knowledge.store.remove_source(ref)

    async def _forget(self) -> None:
        memory = self.memory.device()
        refs = memory.knowledge_refs()
        if not memory.facts() and not memory.turns() and not refs:
            await self._speak(self.persona.line(
                "nothing_remembered", "You haven't asked me to remember anything."))
            return
        prompt = self.persona.line("forget_confirm", "Forget everything you've asked me to remember?")
        if await self._confirmed(prompt):
            try:
                # M5: what this device said to `remember` is in the knowledge
                # base too — out of there first, so a failure leaves both
                if refs and self.knowledge is not None:
                    await asyncio.to_thread(self._forget_in_knowledge, refs)
                memory.forget()
                # M7: what this device said is in the interaction log too
                if self.learning.settings.log:
                    self.learning.log.forget(memory.device)
            except Exception as exc:  # noqa: BLE001 — still stored: do not say otherwise
                log.error("could not forget for %s: %s", memory.device, exc)
                await self._speak(self.persona.line("error"))
                return
            self._turn_said = None  # and this exchange is not remembered either
            await self._speak(self.persona.line("forgotten", "Forgotten."))
        else:
            await self._speak(self.persona.line("forget_kept", "I'll keep it."))

    def _params_for(self, label: str, text: str) -> dict:
        """An edge tool declares typed params (``jarvis/skills/edge.py``) and
        gets them by type; every other skill by its own slot rules."""
        try:
            manifest = self.registry.manifest(label)
        except Exception:  # noqa: BLE001 — not a registered skill / a fake
            manifest = None
        if manifest is not None and manifest.origin == "edge":
            return _slots.extract_typed(manifest.params, text)
        if manifest is not None and manifest.origin == "learned" and manifest.params:
            return _learned_params(manifest.params, text)
        return self._slot_extract(label, text)

    async def _fill_missing(self, label: str, params: dict) -> dict | None:
        """An edge tool said without a required param ("set a timer"): ask
        for it ("How long, sir?") and take it from the answer ("five
        minutes"). ``None`` when the answer didn't have it either — said so."""
        try:
            manifest = self.registry.manifest(label)
        except Exception:  # noqa: BLE001 — not a registered skill / a fake
            return params
        if manifest.origin == "builtin":
            return await self._ask_for_builtin(label, params)
        if manifest.origin != "edge":
            return params
        from jarvis.skills.edge import missing

        params = dict(params)
        for name, spec, question in missing(manifest, params):
            answer = await self._ask(question)
            found = _slots.extract_typed({name: spec}, answer or "")
            if name not in found and spec.get("type") in ("text", "name") and (answer or "").strip(" .!?"):
                found = {name: answer.strip(" .!?")}  # asked for the text itself: all of it
            if name not in found:
                await self._speak(await self._phrase("I didn't catch that, sir."))
                return None
            params.update(found)
        return params

    async def _ask_for_builtin(self, label: str, params: dict) -> dict | None:
        """A builtin said without something it needs ("adjust the brightness"):
        its own ``question`` is asked, once, and its ``answered`` reads the
        answer. ``None`` when the answer didn't have it either — said so. A
        hook that raises is no reason to lose the turn: the skill runs as is."""
        try:
            prompt = self.registry.question(label, params)
        except Exception as exc:  # noqa: BLE001 — a fake registry, or a broken rewrite
            log.debug("%s has no question to ask (%s)", label, exc)
            return params
        if not prompt:
            return params
        answer = await self._ask(prompt)
        try:
            filled = self.registry.answered(label, params, answer or "")
        except Exception as exc:  # noqa: BLE001 — a broken rewrite
            log.warning("%s could not read the answer: %s", label, exc)
            filled = None
        if filled is None:
            await self._speak(await self._phrase("I didn't catch that, sir."))
        return filled

    async def refresh_skills(self) -> None:
        """An edge declared new tools (``RemoteServer.on_tools_changed``):
        retrain on a rebuilt registry and stage both for the merge gate, the
        same way a learned skill lands. Nothing to ask, nothing to self-check:
        the tools are the edge's, and a bad example list costs only them."""
        registry = self._latest_registry().rebuilt()
        examples = self._corpus(registry.manifests())
        kind, payload = await self._train_and_load(examples)
        if kind != "ok":
            log.error("retrain for the edge's tools failed: %s", payload)
            return
        _train_result, classifier = payload
        if self._staged is not None:
            close = getattr(self._staged[0], "close", None)
            if callable(close):
                close()
        self._staged = (classifier, registry)
        log.info("edge tools learned; staged for the next safe point")

    def _action_for(self, label: str) -> str:
        meta = self.intent_meta.get(label)
        return meta.action if meta is not None else label

    def _generate(self, spec, existing_source, feedback=None):
        """Bound to `self.claude_client` so `build()`/the flows never import
        `anthropic` — passed as the flows' `generate` callable."""
        return self.claude_client.generate_skill(spec, existing_source, feedback)

    # -- M2/M2.5: skill factory, run as background learning jobs -------------

    async def _run_flow(self, flow) -> None:
        """Run a teach/edit/revert *dialog* in the foreground, then hand what
        it gathered to a background job and return — the session carries on
        while the skill is built (PRD/milestone-2.5-background-learning.md)."""
        request: LearningRequest | None = await flow.run()
        if request is None:
            log.info("%s dialog ended without a request", type(flow).__name__)
            return
        await self._start_learning(request)

    async def _start_learning(self, request: LearningRequest, announce: bool = True) -> None:
        ahead = list(self._jobs)[-1] if self._jobs else None
        task = asyncio.ensure_future(self._learn(request, self._last_job, self._listening_device()))
        # registered before any await, so a dialog started right after this
        # already sees the name as busy
        self._jobs[request.name] = task
        self._last_job = task
        if not announce:
            return  # M7: the caller has already said what it is doing
        if ahead is None:
            await self._speak("I'll work on that in the background, sir.")
        else:
            await self._speak(f"I'll get to that after '{ahead}', sir.")

    def learning_names(self) -> set[str]:
        """Skills with a queued or running background job."""
        return set(self._jobs)

    def pending_questions(self) -> list[str]:
        """Background questions waiting for the next safe point."""
        return [d.prompt for d in self._decisions if not d.future.done()]

    async def _learn(
        self, request: LearningRequest, previous: asyncio.Task | None, origin: str | None = None
    ) -> None:
        """One background job: wait for the one ahead of it, then build →
        validate → sandbox (`LearningJob`) → retrain → self-check → keep
        decision → stage. Never raises into the loop. What it says goes to
        ``origin``, the edge it was asked from."""
        _ORIGIN.set(origin)  # this task's own context: only this job's lines
        name = request.name
        outcome: FlowOutcome | None = None
        try:
            if previous is not None:
                # `wait`, not `await previous`: cancelling this job must not
                # cancel the one ahead of it
                await asyncio.wait({previous})
            decide = self._decide
            if request.autonomous and self.learning.settings.auto_permissions:
                decide = _granted
            job = LearningJob(
                request,
                notify=self._notify,
                decide=decide,
                registry=self._latest_registry(),
                generate=self._generate,
                sandbox=self.sandbox,
                max_attempts=self.config.factory.max_generate_attempts,
                announce_decline=self.handover is None,
            )
            outcome = await job.run()
            if outcome.accepted:
                await self._retrain_and_stage(outcome, request.versioning, request)
            else:
                log.info("%s job not accepted: %s", name, outcome.reason)
                self._autonomous_done(request, False)
                if outcome.cannot is not None and request.autonomous and request.versioning == "new":
                    try:
                        self.learning.state.set_request_status(request.name, "cannot", reason=outcome.cannot)
                    except OSError as exc:
                        log.error("could not record why %s was not built: %s", request.name, exc)
                if outcome.cannot is not None and self.handover is not None:
                    self._offer_handover(request, outcome.cannot, origin)
        except asyncio.CancelledError:
            self._unstage(outcome.name if outcome and outcome.name else name)
            raise
        except Exception:  # noqa: BLE001 — a job must never take the loop down
            log.exception("learning job for %s crashed", name)
            self._unstage(outcome.name if outcome and outcome.name else name)
            self._autonomous_done(request, False)
            self._queue_notice(f"Something went wrong while I was learning '{name}', sir.")
        finally:
            if self._jobs.get(name) is asyncio.current_task():
                del self._jobs[name]

    def _autonomous_done(self, request: LearningRequest, built: bool) -> None:
        """M7: how a build JARVIS started by itself ended, for the same-day
        request check."""
        if not request.autonomous or request.versioning != "new":
            return
        try:
            self.learning.state.set_request_status(request.name, "built" if built else "failed")
        except OSError as exc:
            log.error("could not record how learning %s ended: %s", request.name, exc)

    async def _retrain_and_stage(
        self, outcome: FlowOutcome, versioning: str, request: LearningRequest | None = None
    ) -> None:
        """Retrain against the *latest* registry (staged-but-unmerged skills
        included, so back-to-back jobs don't erase each other), self-check,
        ask to keep it (not for revert), then promote + stage for the merge
        gate — see PRD/milestone-2-skill-factory.md decisions 2–3 and
        PRD/milestone-2.5-background-learning.md decisions 5–7."""
        name = outcome.name
        removing = versioning == "remove"
        registry = self._latest_registry()
        other_manifests = [m for m in registry.manifests() if m.name != name]
        if removing:
            # "relearn the module" without the removed skill: retrain on every
            # *remaining* skill's examples, nothing added.
            examples = self._corpus(other_manifests)
        else:
            examples = self._corpus(other_manifests + [outcome.manifest])

        kind, payload = await self._train_and_load(examples)
        if kind != "ok":
            log.error("retrain failed for %s: %s", name, payload)
            self._unstage(name)
            msg = (
                f"I couldn't retrain without '{name}', sir — I've left it in place."
                if removing
                else f"'{name}' didn't train cleanly, sir. I've set it aside."
            )
            self._queue_notice(msg)
            if request is not None:
                self._autonomous_done(request, False)
            return

        train_result, classifier = payload
        try:
            if not self._self_check(classifier, outcome.manifest, present=not removing):
                self._discard_unused_version(train_result)
                self._unstage(name)
                msg = (
                    f"Something looked off after removing '{name}', sir; I've left it as it was."
                    if removing
                    else f"I set '{name}' aside, sir; it didn't check out in practice."
                )
                self._queue_notice(msg)
                if request is not None:
                    self._autonomous_done(request, False)
                return

            autonomous = request is not None and request.autonomous
            if versioning not in ("revert", "remove") and not autonomous:
                description = outcome.manifest.description.rstrip(".")
                description = description[:1].lower() + description[1:]
                keep = await self._decide(
                    f"I've finished '{name}', sir. I can now {description}. Shall I keep it?"
                )
                if not keep:
                    self._discard_unused_version(train_result)
                    self._unstage(name)
                    self._queue_notice(f"I've set '{name}' aside, sir.")
                    return
        except BaseException:
            # cancelled (shutdown) while waiting for the keep answer
            self._discard_unused_version(train_result)
            self._unstage(name)
            raise

        override = request is not None and request.override
        target = _flows.override_source_path(name) if override else _flows.learned_source_path(name)
        previous = target.read_text(encoding="utf-8") if target.is_file() else None
        new_registry = self._promote_files(
            name, outcome.module_source, versioning, outcome, override=override
        )
        if self._staged is not None:
            # an earlier job's staged model is superseded — this one was
            # trained on a corpus that already includes that skill
            close = getattr(self._staged[0], "close", None)
            if callable(close):
                close()
        self._staged = (classifier, new_registry)
        if versioning != "remove":
            # a skill switched off for failing is back once it is taught, edited or reverted
            self.learning.state.enable(name)
        if request is not None and request.autonomous:
            self._autonomous_done(request, True)
            if versioning == "new":
                description = outcome.manifest.description.rstrip(".")
                description = description[:1].lower() + description[1:]
                self.learning.state.add_event("skill", name.replace("_", " "))
                self._queue_announcement(
                    f"I've learned to {description}, sir. Ask me again and I'll do it."
                )
            else:
                self._self_changes.append({
                    "name": name, "previous": previous, "override": override,
                    "left": self.learning.settings.probation_calls, "at": self._clock(),
                })
                if override:
                    self._publish(
                        name, outcome.module_source,
                        f"JARVIS rewrote {name} after it failed\n\n"
                        f"Asked {request.utterance!r}.\n{request.spec.description[:1500]}",
                    )
                    self.learning.state.add_event("rewrite", name.replace("_", " "))
                    self._queue_announcement(
                        f"I've rewritten '{name}', sir, after it failed. "
                        "Say 'undo that' to go back."
                    )
                else:
                    self.learning.state.add_event("repair", name.replace("_", " "))
                    self._queue_announcement(f"I've repaired '{name}', sir. Say 'undo that' to go back.")
            return
        verb = {"new": "learned", "edit": "updated", "revert": "reverted", "remove": "removed"}[versioning]
        if versioning == "new":
            self.learning.state.add_event("skill", name.replace("_", " "))
        self._queue_announcement(f"I've {verb} '{name}', sir. My capabilities are updated.")

    async def _default_train_and_load(self, examples):
        worker = RetrainWorker()
        await asyncio.to_thread(
            worker.start, examples, self.config.nlu.embedding_model, self.config.nlu_model_dir
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + RETRAIN_TIMEOUT_S
        try:
            while True:
                result = await asyncio.to_thread(worker.poll, 0.5)
                if result is not None:
                    break
                if loop.time() > deadline:
                    worker.terminate()
                    result = ("error", f"retrain timed out after {RETRAIN_TIMEOUT_S:.0f}s")
                    break
                if worker.exited():
                    result = await asyncio.to_thread(worker.poll, 0.5)
                    if result is None:
                        result = ("error", "retrain worker exited without a result")
                    break
        except asyncio.CancelledError:
            worker.terminate()
            raise
        kind, payload = result
        if kind != "ok":
            return result
        classifier = await asyncio.to_thread(
            Classifier.load,
            self.config.nlu_model_dir,
            self.config.nlu.embedding_model,
            self.config.nlu.threshold,
            self.config.nlu.similarity_floor,
        )
        return "ok", (payload, classifier)

    def _latest_registry(self):
        """The registry the *next* turn will use: a staged-but-unmerged one if
        there is one, else the live one."""
        return self._staged[1] if self._staged is not None else self.registry

    def _unstage(self, name: str) -> None:
        (_flows.staging_dir() / f"{name}.py").unlink(missing_ok=True)

    # -- M2.5: background notices + questions, spoken at safe points --------

    def _listening_device(self) -> str | None:
        """The edge the speaker is connected to now
        (``RemoteLink.connected_device_id``); None for the local speaker, or
        with no edge connected. (Not :meth:`_device`, which names whose turn
        it is, for memory, and falls back to ``local``.)"""
        return getattr(self.tts, "connected_device_id", None)

    def _where(self, origin: str | None) -> str | None:
        """The device a line for ``origin`` is for. One that follows the owner
        (Edith's) goes to the room they last spoke in, if that is known."""
        if origin is None or not origin.startswith(_OWNER):
            return origin
        rooms = getattr(self, "rooms", None)
        room = rooms.owner_room() if rooms is not None else None
        return room or origin[len(_OWNER):] or None

    def _here(self, origin: str | None) -> bool:
        """Can a line for ``origin`` be said now? Only to the device that
        asked (or, for Edith, the owner's room); anything without an origin,
        to whoever is listening."""
        where = self._where(origin)
        return where is None or where == self._listening_device()

    def _queue_announcement(self, text: str) -> None:
        origin = _ORIGIN.get()
        if self._pending_announcement and self._announcement_origin == origin:
            text = f"{self._pending_announcement} {text}"
        elif self._pending_announcement:
            self._notices.append((self._pending_announcement, self._announcement_origin))
        self._pending_announcement = text
        self._announcement_origin = origin

    def _queue_notice(self, text: str) -> None:
        self._notices.append((text, _ORIGIN.get()))

    async def _notify(self, text: str) -> None:
        """`LearningJob`'s `notify` — never speaks directly."""
        self._queue_notice(text)

    async def _decide(self, prompt: str, words: list[str] | None = None) -> bool:
        """`LearningJob`'s `decide` — queue a yes/no question and wait until a
        safe point has asked it and got a clear answer. ``words``, if given,
        gets the answer as said."""
        decision = _Decision(
            prompt, asyncio.get_running_loop().create_future(), origin=_ORIGIN.get()
        )
        self._decisions.append(decision)
        try:
            answer = await decision.future
            if words is not None:
                words.append(decision.words)
            return answer
        finally:
            if decision in self._decisions:
                self._decisions.remove(decision)

    async def _ask_in_words(self, decision: _Decision, unprompted: bool) -> None:
        """A free-text background question (M12): the words are the answer.
        Nothing heard leaves it waiting, unsaid for ``_REASK_S``: it is
        answered by "tell Edith …" (or a bare yes) whenever the owner is
        ready, and never sent empty (2026-12-30: every empty answer, the TV
        heard on the Voice PE, asked it again, and the third was sent to her,
        who asked again)."""
        decision.asked_at = time.monotonic()
        try:
            answer = (await self._ask(decision.prompt)).strip()
        except _Cancelled:
            answer = ""
        self.state = "idle"
        if not answer or _MISHEARD_NOTHING.fullmatch(answer):
            return
        if not decision.future.done():
            decision.future.set_result(answer)
        for _ in range(3):
            await asyncio.sleep(0)

    async def _answered_her(self, text: str) -> bool:
        """A question of Edith's was said and waits: this sentence, if it is
        an answer ("Tell Edith, yes.", "Can't Edith, yes.", "Yes."), goes to
        her, and nothing else hears it."""
        waiting = [d for d in self._decisions
                   if d.free and d.asked_at is not None and not d.future.done() and self._here(d.origin)]
        if not waiting:
            return False
        answer = _answer_for_her(text, self._helper_name())
        if answer is None:
            return False
        self._note_path("handover")
        log.info("an answer for Claude Code's question: %r", answer)
        for decision in waiting:
            decision.future.set_result(answer)
        await self._speak(self._named_line("claude_answered", "I've given {name} your answer, sir."))
        for _ in range(3):
            await asyncio.sleep(0)
        return True

    async def _ask_free(self, prompt: str) -> str:
        decision = _Decision(
            prompt, asyncio.get_running_loop().create_future(), origin=_ORIGIN.get(), free=True
        )
        self._decisions.append(decision)
        try:
            return await decision.future
        finally:
            if decision in self._decisions:
                self._decisions.remove(decision)

    # -- M12: what the factory cannot build, Claude Code builds -------------------------

    def _helper_name(self) -> str:
        """What JARVIS calls Claude Code: ``[claude_code] name``, e.g. "Edith"."""
        for source in (self.handover, self.helper, getattr(self.config, "claude_code", None)):
            name = str(getattr(source, "name", "") or "").strip()
            if name:
                return name
        return "Claude Code"

    async def _claude_progress(self, text: str) -> None:
        """"How is Edith getting on?": what the bridge knows of the running
        session (or the last one today), said in a few sentences."""
        name = self._helper_name()
        bridge = self.handover or self.helper
        if bridge is None:
            await self._speak(self._named_line("claude_unplugged", "{name} is not connected to me, sir."))
            return
        try:
            job = await asyncio.to_thread(bridge.progress)
        except _handover.HandoverUnavailable as exc:
            log.warning("progress of Claude Code: %s", exc)
            await self._speak(self._named_line("claude_unreachable", "I can't reach {name} just now, sir."))
            return
        if not job:
            await self._speak(self._named_line("claude_idle", "{name} has nothing of mine to work on, sir."))
            return
        what = _yours(str(job.get("what", "")).strip().rstrip("."))
        last = str(job.get("last") or "").strip()
        state = job.get("state")
        if state == "running":
            parts = [f"{name} is still learning to {what}, sir, {_minutes_said(int(job.get('minutes', 0)))} in."]
            if job.get("blocked"):
                parts.append("It is stuck at a prompt on its screen and needs someone at the keyboard.")
            elif job.get("waiting"):
                parts.append("It is waiting for your answer to its question.")
            work = job.get("work") or {}
            commits = int(work.get("commits") or 0)
            if commits:
                subject = str(work.get("last_commit") or "").replace("`", "").strip()
                line = f"{commits} commit{'s' if commits != 1 else ''} so far"
                parts.append(f"{line}, the last: {subject}." if subject else f"{line}.")
            elif work.get("changed"):
                n = int(work["changed"])
                parts.append(f"{n} file{'s' if n != 1 else ''} changed, nothing committed yet.")
            if last and not job.get("blocked"):
                parts.append(f"Its last word: {last}")
            await self._speak(" ".join(parts))
            return
        ago = _minutes_said(int(job.get("minutes_ago", 0)))
        if state == "done":
            await self._speak(f"{name} finished learning to {what} {ago} ago, sir. {last}".strip())
        elif state == "cancelled":
            await self._speak(f"You stopped {name} learning to {what} {ago} ago, sir.")
        else:
            await self._speak(f"{name} gave up on learning to {what}, sir. {last}".strip())

    def _named_line(self, key: str, default: str) -> str:
        return self.persona.line(key, default).replace("{name}", self._helper_name())

    def _line_with(self, key: str, default: str, text: str) -> str:
        line = self._named_line(key, default)
        return line.replace("{text}", text) if "{text}" in line else f"{line} {text}".strip()

    async def _talk_to_helper(self, text: str, kind: str, body: str) -> None:
        """Said to Edith by name (2026-12-25). While she works: passed into
        her session (a question marked as one, her reply said when it comes;
        a message while she waits for an answer is that answer). With
        nothing running: a task or a message starts a job that knows her
        last one today; a question is answered with how that one went."""
        self._note_path("handover")
        if self.handover is None:
            await self._speak(self._named_line("claude_unplugged", "{name} is not connected to me, sir."))
            return
        try:
            running = await asyncio.to_thread(self.handover.open_jobs)
        except _handover.HandoverUnavailable as exc:
            log.warning("talking to Claude Code: %s", exc)
            await self._speak(self._named_line("claude_unreachable", "I can't reach {name} just now, sir."))
            return
        if not running:
            if kind == "question":
                await self._claude_progress(text)
            else:
                await self._task_for_helper(text, body, follows=True)
            return
        job = running[-1]
        question = kind == "question"
        try:
            out = await asyncio.to_thread(self.handover.message, job["id"], body, question)
        except _handover.HandoverUnavailable as exc:
            log.warning("a message for Claude Code job %s: %s", job["id"], exc)
            await self._speak(self._named_line("claude_unreachable", "I can't reach {name} just now, sir."))
            return
        log.info("Claude Code job %s: %s from the owner %r", job["id"], kind, body)
        if (out or {}).get("answered"):
            # her question, which JARVIS may still be waiting to ask: answered
            for decision in self._decisions:
                if decision.free and not decision.future.done():
                    decision.future.set_result(body)
            await self._speak(self._named_line("claude_answered", "I've given {name} your answer, sir."))
        elif question:
            await self._speak(self._named_line("claude_asked", "I've asked {name}, sir. I'll pass on the answer."))
        else:
            await self._speak(self._named_line("claude_told", "I've told {name}, sir."))
        # her reply comes as an event: make sure this job is being followed
        # (from where it was left, so nothing she said is said twice)
        known = self.handover_state.jobs().get(job["id"]) if self.handover_state is not None else None
        if known is not None:
            self._follow_handover(job["id"], int(known.get("after", 0)), known.get("device"))

    async def _task_for_helper(self, text: str, task: str, follows: bool = False) -> None:
        """"Send Edith a task to …": asked for by name, so handed over at once,
        in a task of its own (the bridge takes a while to start a session)."""
        self._note_path("handover")
        if self.handover is None:
            await self._speak(self._named_line("claude_unplugged", "{name} is not connected to me, sir."))
            return
        name = self._new_skill_name(task)
        request = LearningRequest(
            versioning="new", name=name,
            spec=SkillSpec(name=name, description=task, examples=[task]),
            utterance=text,
        )
        log.info("asked to hand %r to Claude Code: %s", task, name)
        await self._speak(self._named_line("handing_over", "Very well, sir. I'll hand it to {name}."))
        key = f"ask:{name}"
        origin = self._listening_device()

        async def go() -> None:
            _ORIGIN.set(origin)
            try:
                await self._hand_over(request, ASKED_DIRECTLY, origin, line="handed_over_asked",
                                      follows=follows)
            finally:
                if self._handovers.get(key) is asyncio.current_task():
                    del self._handovers[key]
        self._handovers[key] = asyncio.ensure_future(go())

    def _offer_handover(self, request: LearningRequest, reason: str, origin: str | None) -> None:
        """The factory said CANNOT: ask the owner before anything goes to
        Claude Code (2026-12-18: a build JARVIS started by itself, from a
        mishearing, went straight to Edith). In a task of its own, so the
        learning queue does not wait for the answer; "cancel Edith" or a
        shutdown withdraws it."""
        key = f"offer:{request.name}"
        if key not in self._handovers:
            self._handovers[key] = asyncio.ensure_future(self._offered(key, request, reason, origin))

    async def _offered(self, key: str, request: LearningRequest, reason: str, origin: str | None) -> None:
        _ORIGIN.set(origin)
        try:
            spec = request.spec
            what = _yours((spec.description if spec is not None else request.name).strip().rstrip("."))
            offer = self._named_line(
                "handover_offer", "I can't build '{what}' myself, sir. Shall I hand it to {name}?"
            ).replace("{what}", what)
            words: list[str] = []
            if not await self._decide(offer, words):
                log.info("%s not handed to Claude Code: the owner did not say yes", request.name)
                self._queue_notice(self._named_line("handover_declined", "Very well, sir. I'll leave it."))
                return
            said = words[0] if words else ""
            name = re.escape(self._helper_name())
            adds = _adds_to_yes(re.sub(name, "", said, flags=re.IGNORECASE))
            await self._hand_over(request, reason, origin, said=said if adds else "")
        finally:
            if self._handovers.get(key) is asyncio.current_task():
                del self._handovers[key]

    async def _cancel_helper(self) -> None:
        """"Cancel Edith": withdraw an offer not yet answered, and stop the
        session the bridge is running."""
        stopped = False
        offers = [t for k, t in self._handovers.items() if k.startswith(("offer:", "ask:"))]
        for task in offers:
            task.cancel()
        if offers:
            await asyncio.gather(*offers, return_exceptions=True)
            stopped = True
        unreachable = False
        if self.handover is not None:
            try:
                open_jobs = await asyncio.to_thread(self.handover.open_jobs)
                for job in open_jobs:
                    if await asyncio.to_thread(self.handover.cancel, job["id"]):
                        stopped = True
                    log.info("Claude Code job %s cancelled by the owner", job["id"])
                    follow = self._handovers.get(job["id"])
                    if follow is not None:
                        follow.cancel()
                        await asyncio.gather(follow, return_exceptions=True)
                    self.handover_state.drop(job["id"])
            except _handover.HandoverUnavailable as exc:
                log.warning("cancelling Claude Code: %s", exc)
                unreachable = True
        if stopped:
            await self._speak(self._named_line("claude_cancelled", "Very well, sir. I've stopped {name}."))
        elif unreachable:
            await self._speak(self._named_line("claude_unreachable", "I can't reach {name} just now, sir."))
        elif self.handover is None:
            await self._speak(self._named_line("claude_unplugged", "{name} is not connected to me, sir."))
        else:
            await self._speak(self._named_line("claude_idle", "{name} has nothing of mine to work on, sir."))

    async def _hand_over(self, request: LearningRequest, reason: str, origin: str | None,
                         said: str = "", line: str = "handed_over", follows: bool = False) -> None:
        """The owner said yes: start a Claude Code session for it through
        the bridge, and follow it in a task of its own (it may take hours, and
        must not hold up the learning queue). If the bridge will not, the
        factory's no stands."""
        spec = request.spec
        what = spec.description if spec is not None else request.name
        body = {
            "what": what,
            "heard": request.utterance or what,
            "examples": list(spec.examples) if spec is not None else [],
            "reason": reason,
            "device": origin,
            "name": self._helper_name(),
        }
        if said:
            # "Yes, and tell her to do it through Home Assistant" (2026-12-22)
            body["said"] = said
        if reason == ASKED_DIRECTLY:
            body["direct"] = True
        if follows:
            # the bridge adds her last job today, if there was one
            body["follows"] = True
        try:
            job = await asyncio.to_thread(self.handover.start, body)
        except _handover.HandoverUnavailable as exc:
            log.warning("could not hand %s to Claude Code: %s", request.name, exc)
            self._queue_notice(f"I can't learn that one, sir. {reason}")
            return
        log.info("handed %s to Claude Code: job %s, branch %s", request.name, job["id"], job.get("branch"))
        self.handover_state.set(job["id"], after=0, device=origin)
        if request.autonomous:
            # asked for again today: "I'm already learning that", not another offer
            try:
                self.learning.state.set_request_status(request.name, "building")
            except OSError as exc:
                log.error("could not record the hand-over of %s: %s", request.name, exc)
        if line == "handed_over_asked":
            self._queue_notice(self._named_line(
                line, "{name} has it, sir. I'll pass on anything {name} asks."))
        else:
            self._queue_notice(self._named_line(
                "handed_over",
                "That one is beyond my workshop, sir, so I've handed it to {name}. "
                "I'll pass on anything it asks.",
            ))
        self._follow_handover(job["id"], 0, origin)

    def _follow_handover(self, job_id: str, after: int, origin: str | None) -> None:
        if job_id not in self._handovers:
            self._handovers[job_id] = asyncio.ensure_future(self._follow(job_id, after, origin))

    async def _follow(self, job_id: str, after: int, origin: str | None) -> None:
        """Pass on what the session says, ask what it asks, until it is done.
        One long poll at a time, each an ``asyncio.to_thread``. Its lines
        follow the owner from room to room (known issue #26)."""
        _ORIGIN.set(owner_origin(origin))
        backoff = 5.0
        try:
            while True:
                try:
                    events = await asyncio.to_thread(
                        self.handover.events, job_id, after, _handover.POLL_WAIT_S
                    )
                except _handover.HandoverUnavailable as exc:
                    log.warning("Claude Code job %s: %s; trying again in %.0f s", job_id, exc, backoff)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 300.0)
                    continue
                backoff = 5.0
                for event in events:
                    finished = await self._handover_event(job_id, event)
                    after = event["n"]
                    self.handover_state.set(job_id, after=after, device=origin)
                    if finished:
                        self.handover_state.drop(job_id)
                        return
        finally:
            if self._handovers.get(job_id) is asyncio.current_task():
                del self._handovers[job_id]

    async def _handover_event(self, job_id: str, event: dict) -> bool:
        """One event from the bridge; True when the job is over."""
        kind, text = event.get("kind"), str(event.get("text", "")).strip()
        log.info("Claude Code job %s: %s %r", job_id, kind, text)
        if kind == "question":
            answer = await self._ask_free(self._line_with("claude_asks", "{name} asks, sir: {text}", text))
            try:
                await asyncio.to_thread(self.handover.answer, job_id, event.get("qid", ""), answer)
            except _handover.HandoverUnavailable as exc:
                log.warning("could not pass the answer to Claude Code job %s: %s", job_id, exc)
            return False
        if kind == "progress":
            self._queue_notice(self._line_with("claude_says", "From {name}, sir: {text}", text))
            return False
        if kind == "reply":
            self._queue_notice(self._line_with("claude_replies", "{name} says, sir: {text}", text))
            return False
        if kind == "done":
            self._queue_notice(self._line_with("claude_done", "{name} has finished, sir. {text}", text))
            return True
        if kind == "failed":
            self._queue_notice(self._line_with("claude_failed", "{name} could not do it, sir. {text}", text))
            return True
        return False  # "started", or anything newer than this brain

    async def resume_handovers(self) -> None:
        """At startup: follow the jobs still open on the bridge, from the last
        event this brain (or the one before it) passed on."""
        if self.handover is None:
            return
        try:
            open_jobs = await asyncio.to_thread(self.handover.open_jobs)
        except _handover.HandoverUnavailable as exc:
            log.info("no Claude Code jobs picked up: %s", exc)
            return
        known = self.handover_state.jobs()
        for job in open_jobs:
            seen = known.get(job["id"], {})
            self._follow_handover(job["id"], int(seen.get("after", 0)), seen.get("device", job.get("device")))

    async def stop_handovers(self) -> None:
        """Stop following (shutdown). The sessions go on; the next brain picks
        them up."""
        tasks = list(self._handovers.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._handovers.clear()

    async def _speak_notices(self) -> None:
        """The queued notices for whoever is listening, oldest first; those
        for a device that is not connected wait for it."""
        while True:
            entry = next((n for n in self._notices if self._here(n[1])), None)
            if entry is None:
                return
            self._notices.remove(entry)
            await self._speak(entry[0])
            # what "repeat that" says next in that room (2026-12-24: Edith's
            # word was said here, and the hand-over line before it repeated)
            self._last_said[self._where(entry[1]) or self._device()] = (self._next_said(), entry[0])

    async def _safe_point(self, unprompted: bool = False) -> None:
        """No turn in flight and the user is present (between turns, or just
        before the drop to standby): merge a staged model, speak queued
        notices, and ask pending background questions.

        ``unprompted``: in standby, for the edge that asked (:meth:`_offer`).
        Each question is asked once that way, and no answer is not an unclear
        one — the watch may be in a pocket; the next session asks again."""
        self.state = "idle"
        await self._merge_gate()
        await self._speak_notices()
        for decision in list(self._decisions):
            if decision.future.done() or not self._here(decision.origin):
                continue
            if decision.free and decision.asked_at is not None \
                    and time.monotonic() - decision.asked_at < _REASK_S:
                continue  # said already: waits for "tell Edith …"
            if unprompted:
                if decision.offered:
                    continue
                decision.offered = True
            if decision.free:
                await self._ask_in_words(decision, unprompted)
                continue
            heard: list[str] = []

            async def ask(prompt: str) -> str:
                heard.append(await self._ask(prompt))
                return heard[-1]
            try:
                answer = await ask_yes_no_or_none(ask, decision.prompt)
            except _Cancelled:
                answer = None
            if answer is not None and heard:
                decision.words = heard[-1].strip()
            self.state = "idle"
            if answer is None and unprompted:
                continue
            if answer is None:
                decision.unclear += 1
                if decision.unclear < _MAX_UNCLEAR_ANSWERS:
                    continue  # still pending; asked again at the next safe point
                await self._speak("I'll take that as a no, sir.")
                answer = False
            if not decision.future.done():
                decision.future.set_result(answer)
            # let the job run its synchronous tail (promote + stage, or
            # discard + notice) so "try me" holds on the very next turn
            for _ in range(3):
                await asyncio.sleep(0)
        await self._merge_gate()
        await self._speak_notices()
        self._maybe_retrain_phrasings()

    def _offer_due(self) -> bool:
        """A background question for the connected edge, not yet offered."""
        device = self._listening_device()
        return device is not None and any(
            self._where(d.origin) == device and not d.offered and not d.future.done()
            and not (d.free and d.asked_at is not None and time.monotonic() - d.asked_at < _REASK_S)
            for d in self._decisions
        )

    async def _offer(self) -> None:
        """Standby, and the edge a job was asked from is connected with its
        question waiting ("I've finished it — shall I keep it?"): ask now
        rather than at its next wake, then stand by again. A job asked on the
        local mic still waits for the wake word: nobody in the room is talked
        at out of the blue."""
        await self._safe_point(unprompted=True)
        if self.running:
            await self._enter_standby()

    async def _idle_tick(self) -> None:
        """Outside a wake session (standby): merge and speak notices, but never
        ask a question unprompted — those wait for the next session."""
        if self._in_session:
            return
        await self._merge_gate()
        await self._speak_notices()
        self._maybe_retrain_phrasings()

    async def _idle_loop(self) -> None:
        while self.running:
            await asyncio.sleep(0.5)
            try:
                await self._idle_tick()
            except Exception:  # noqa: BLE001
                log.exception("idle tick failed")

    async def cancel_learning(self) -> None:
        """Cancel every queued/running job (shutdown). Each job cleans up its
        own staging file and unstaged model version on the way out."""
        tasks = list(self._jobs.values())
        for task in tasks:
            task.cancel()
        for decision in self._decisions:
            decision.future.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._jobs.clear()
        self._decisions.clear()
        self._last_job = None

    def _self_check(self, classifier: Classifier, manifest, *, present: bool = True) -> bool:
        """A freshly-trained model must still classify the seed intents sanely
        before it's ever staged — PRD: "new model must load and still classify
        the seed examples sanely."

        For `present=True` (teach/edit/revert) the new/changed skill's own
        examples must also resolve to it. For `present=False` (remove) it's
        the mirror image — those same examples must *not* resolve to the
        just-removed skill any more (proving the retrain actually dropped
        it)."""
        for text, expected in _SELF_CHECK_SEED_PROBES:
            label, _ = classifier.predict(text)
            if label != expected:
                log.warning("self-check regression: %r -> %s (expected %s)", text, label, expected)
                return False
        for text in manifest.examples:
            label, _ = classifier.predict(text)
            if present and label != manifest.name:
                log.warning(
                    "self-check: %r -> %s (expected %s)", text, label, manifest.name
                )
                return False
            if not present and label == manifest.name:
                log.warning(
                    "self-check: %r still -> %s after removal", text, manifest.name
                )
                return False
        return True

    def _discard_unused_version(self, train_result) -> None:
        """A trained-but-never-staged model version — self-check failed, or
        the user declined the confirm. Delete it so disk state matches the
        live (unchanged) `self.nlu`."""
        shutil.rmtree(train_result.path, ignore_errors=True)

    def _promote_files(
        self, name: str, module_source: str | None, versioning: str, outcome: FlowOutcome,
        *, override: bool = False,
    ):
        """Write the confirmed module to `skills/learned/`, with version /
        quarantine bookkeeping per PRD directory-layout decision 4, and
        return a freshly rebuilt registry. The actual `self.registry` swap
        happens later, through `self._staged` + the merge gate.

        `versioning="remove"` has no module to write — it just quarantines the
        existing file and returns the rebuilt (now smaller) registry."""
        registry = self._latest_registry()
        if override:
            # M8: JARVIS's own version of a builtin. The one it replaces (if
            # it was JARVIS's too) is kept as a version; the packaged builtin
            # needs no copy — deleting the override restores it.
            path = _flows.override_source_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file():
                vdir = self.config.skill_versions_dir(name)
                vdir.mkdir(parents=True, exist_ok=True)
                stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                shutil.copy2(path, vdir / f"override.{stamp}.py")
            path.write_text(module_source, encoding="utf-8")
            self._unstage(name)
            return registry.rebuilt()
        learned_path = _flows.learned_source_path(name)
        learned_path.parent.mkdir(parents=True, exist_ok=True)

        if versioning == "remove":
            # No module to write — quarantine the live file (kept for
            # inspection, never re-imported), drop its now-meaningless rollback
            # history, and evict the stale import so a later re-teach of the
            # same name starts clean.
            quarantine_dir = self.config.skill_quarantine_dir
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            if learned_path.is_file():
                stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                shutil.move(str(learned_path), str(quarantine_dir / f"{name}.{stamp}.py"))
            shutil.rmtree(self.config.skill_versions_dir(name), ignore_errors=True)
            sys.modules.pop(f"{LEARNED_PACKAGE}.{name}", None)
            return registry.rebuilt()

        if versioning == "edit":
            old_manifest = registry.manifest(name)
            vdir = self.config.skill_versions_dir(name)
            vdir.mkdir(parents=True, exist_ok=True)
            if learned_path.is_file():
                shutil.copy2(learned_path, vdir / f"v{old_manifest.version}.py")
            self._prune_versions(vdir)
        elif versioning == "revert":
            quarantine_dir = self.config.skill_quarantine_dir
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            if learned_path.is_file():
                stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                shutil.move(str(learned_path), str(quarantine_dir / f"{name}.{stamp}.py"))
            vdir = self.config.skill_versions_dir(name)
            (vdir / f"v{outcome.reverted_from_version}.py").unlink(missing_ok=True)

        learned_path.write_text(module_source, encoding="utf-8")
        self._unstage(name)
        return registry.rebuilt()

    @staticmethod
    def _prune_versions(vdir: Path, keep: int = 3) -> None:
        versions = sorted(
            (int(p.stem[1:]) for p in vdir.glob("v*.py") if p.stem[1:].isdigit()),
            reverse=True,
        )
        for stale in versions[keep:]:
            (vdir / f"v{stale}.py").unlink(missing_ok=True)

    # -- M2 seam: seamless hot-swap -----------------------------------------

    async def _merge_gate(self) -> None:
        """Swap ``self.nlu``/``self.registry`` for a staged replacement, but
        only while idle so an in-flight turn is never disrupted. Speaks any
        queued announcement once the swap lands."""
        if self._staged is not None and self.state == "idle":
            (new_nlu, new_registry), self._staged = self._staged, None
            old_nlu = self.nlu
            self.nlu, self.registry = new_nlu, new_registry
            close = getattr(old_nlu, "close", None)
            if callable(close) and old_nlu is not new_nlu:
                close()
            if self._pending_announcement:
                announcement, self._pending_announcement = self._pending_announcement, None
                # for the device that asked; another, or none, gets it later
                self._notices.insert(0, (announcement, self._announcement_origin))
                await self._speak_notices()

    # -- main loop --------------------------------------------------------

    async def run(self) -> None:
        self.running = True
        self.mic.start()
        self._interrupter.install()
        self._idle_task = asyncio.ensure_future(self._idle_loop())
        await self.resume_handovers()
        if self.knowledge is not None:
            self._knowledge_task = asyncio.ensure_future(self.knowledge.watch())
        try:
            while self.running:
                self.state = "idle"
                await self._merge_gate()
                woke = await self._await_wake()
                if not woke:
                    break
                self.standby = False
                self._in_session = True
                try:
                    if woke == "offer":
                        await self._offer()
                    else:
                        await self._session()
                finally:
                    self._in_session = False
                    self.state = "idle"
                    self.standby = True
                    for listener in list(self.session_listeners):
                        try:
                            listener()
                        except Exception:  # noqa: BLE001
                            log.exception("session listener failed")
        finally:
            self.running = False
            # the re-scan waits for its worker thread before it is done
            self._commit_provisional()
            for task in (self._idle_task, self._knowledge_task, self._phrasing_task):
                if task is not None:
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):  # noqa: BLE001
                        pass
            await self.stop_handovers()
            await self.cancel_learning()
            await self._publishing_done()
            await self._interrupter.shutdown()
            self.mic.stop()
            close = getattr(self.tts, "close", None)
            if callable(close):
                close()

    def stop(self) -> None:
        self.running = False

    @property
    def in_session(self) -> bool:
        """A conversation with JARVIS is going on (M9: don't talk over it)."""
        return self._in_session


# -- the notes files, for "forget about …" ---------------------------------------

_NOTED = re.compile(r"\s*\(noted [^)]*\)\s*$")


def _drop_paragraphs(path: Path, found: list[str]) -> bool:
    """Take the dictated notes that are one of ``found`` out of the knowledge
    base's mirror (one paragraph each). True if anything went."""
    paragraphs = path.read_text(encoding="utf-8").split("\n\n")
    kept = [p for p in paragraphs
            if not any(same_text(_NOTED.sub("", p), f) for f in found)]
    if len(kept) == len(paragraphs):
        return False
    path.write_text("\n\n".join(kept), encoding="utf-8")
    return True


def _drop_note_lines(path: Path, found: list[str]) -> None:
    """The same, from the `note` skill's own log ("<timestamp>  <text>")."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [l for l in lines
            if not any(same_text(l.split("  ", 1)[-1], f) for f in found)]
    if len(kept) != len(lines):
        path.write_text("".join(kept), encoding="utf-8")


def _close(classifier) -> None:
    close = getattr(classifier, "close", None)
    if callable(close):
        close()


def _loggable(params: dict) -> dict:
    """Params as the log can hold them: JSON's own types, else their text."""
    out = {}
    for key, value in (params or {}).items():
        out[key] = value if isinstance(value, (str, int, float, bool)) or value is None else str(value)
    return out


async def _granted(prompt: str) -> bool:
    """``[learning] auto_permissions``: a job's permission question, answered
    yes without asking."""
    log.info("granted without asking (auto_permissions): %s", prompt)
    return True


def _strip_no(text: str) -> tuple[str, bool]:
    """("What is the current date?", True) for "No. What is the current date?"."""
    found = _NO_LEAD.match(text)
    if found and found.end() < len(text):
        return text[found.end():], True
    return text, False


def _same_question(a: str, b: str) -> bool:
    """The same question in other words: "what is today's date" / "what is
    the date of today". Different subjects ("the weather in Paris" / "… in
    London") are different questions."""
    wa, wb = _voice.content_words(a), _voice.content_words(b)
    if not wa or not wb:
        return _mishear.same_words(a, b)
    return len(wa & wb) / len(wa | wb) >= _SAME_QUESTION


#: the repo's tests, for M8's gate on a rewrite of a builtin
_TESTS_DIR = Path(__file__).resolve().parent.parent.parent / "tests"


def tests_for_builtin(name: str) -> tuple[str, ...]:
    """The repo's test files that import builtin ``name``: what its rewrite
    must still pass (``SubprocessSandbox.run_repo_tests``)."""
    pattern = re.compile(
        rf"from jarvis\.skills\.builtin import[^\n]*\b{re.escape(name)}\b"
        rf"|jarvis\.skills\.builtin\.{re.escape(name)}\b"
        rf"|from jarvis\.skills\.builtin import \([^)]*\b{re.escape(name)}\b",
        re.DOTALL,
    )
    if not _TESTS_DIR.is_dir():
        return ()
    found = []
    for path in sorted(_TESTS_DIR.glob("test_*.py")):
        try:
            if pattern.search(path.read_text(encoding="utf-8")):
                found.append(str(path))
        except OSError:
            continue
    return tuple(found)


def _packaged_permissions(name: str) -> frozenset[str]:
    """What the shipped builtin ``name`` was granted, by the person who wrote it."""
    try:
        import importlib

        return frozenset(importlib.import_module(f"jarvis.skills.builtin.{name}").MANIFEST.permissions)
    except Exception:  # noqa: BLE001
        return frozenset()
