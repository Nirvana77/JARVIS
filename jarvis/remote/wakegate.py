"""The edge's wake-word gate (M11 part B): what may leave the machine.

With ``[edge] wake_word`` set, the edge's microphone is open all the time, but
**nothing it hears is sent anywhere until the wake word**: not a segment, and
not even the ``speaking`` flag that says somebody is talking. The rules, in one
place so they can be read and tested without a sound card:

- The detector scores every 80 ms chunk (openWakeWord's frame). A score at or
  over ``threshold`` is a wake; the chunks right after it, which still score
  high, are not another one (``refractory_s``).
- A wake opens the gate. The segment it was said in goes, marked ``woke``;
  so does a segment that had closed up to ``late_s`` before the score crossed
  the line ("Hey Jarvis" said alone ends in silence, and the segmenter can
  close on that a moment before the detector fires).
- Follow-ups go without the wake word while the gate is open: for
  ``follow_s`` after the wake word or after JARVIS's last answer, and for as
  long as a sentence that started inside that window lasts. The end of the
  first sentence after the wake (the one it was said in, or the command after
  a "Hey Jarvis" said alone) starts ``follow_s`` again; no later sentence's
  does (2026-12-28: narration with no 8 s pause in it held the gate open for
  two minutes after a false wake). **Only JARVIS
  speaking restarts it, never the room talking**: measured in the M11 dry-run,
  a window that every sent segment restarted let overheard conversation hold
  it open, and the brain answered that. JARVIS's answer reopens it if it
  answers something this gate sent (within ``answer_s``, so a slow turn still
  gets its follow-up); otherwise an answer or announcement opens nothing.
- ``follow_s`` should stay below the brain's ``[capture] follow_up_s`` (10 s):
  then the brain's own window, and its ``standby``, decide when a
  conversation is over, and the edge never keeps it alive by itself.
- The brain saying ``standby`` (its conversation is over) closes it at once.
- The brain may open it for a moment (M11 part D): right after JARVIS
  announced something in this room, so "explain it" needs no wake word.
  ``listen`` is capped at ``LISTEN_MAX_S``, so the brain can never hold a
  room's microphone open; and the edge chimes when it opens, as it does for
  the wake word.

The gate decides, the edge does the sending. No threads, no model imports:
the scorer is anything with ``score(chunk) -> float`` and ``reset()``.
"""

from __future__ import annotations

import time

import numpy as np

#: openWakeWord's frame: 80 ms at 16 kHz.
CHUNK = 1280

#: the longest the brain can open the gate for, after an announcement
LISTEN_MAX_S = 15.0


class WakeGate:
    def __init__(
        self,
        scorer,
        *,
        threshold: float = 0.5,
        follow_s: float = 8.0,
        answer_s: float = 30.0,
        refractory_s: float = 1.0,
        late_s: float = 1.0,
        clock=time.monotonic,
    ) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"wake threshold must be between 0 and 1, not {threshold}")
        self.scorer = scorer
        self.threshold = threshold
        self.follow_s = follow_s
        self.answer_s = answer_s
        self.refractory_s = refractory_s
        self.late_s = late_s
        self.clock = clock
        self._buffer = np.zeros(0, dtype=np.int16)
        self._open_until = 0.0
        self._quiet_after = 0.0   # no new wake before this (the same word scoring on)
        self._speaking = False
        self._hold = False        # speech that began (or woke) with the gate open
        self._extend = False      # the next held sentence's end restarts follow_s
        self._ended_held = False  # a held sentence just ended: its segment goes
        self._mark = False        # the next segment sent is the one the wake was in
        self._late = None         # (segment, closed at) held back in case a wake follows
        self._last_sent = float("-inf")
        self.last_score = 0.0

    # -- the detector --------------------------------------------------

    def feed(self, samples: np.ndarray) -> bool:
        """16 kHz int16 samples off the mic. True if the wake word fired in them."""
        self._buffer = np.concatenate([self._buffer, np.asarray(samples, dtype=np.int16)])
        woke = False
        while len(self._buffer) >= CHUNK:
            chunk, self._buffer = self._buffer[:CHUNK], self._buffer[CHUNK:]
            self.last_score = float(self.scorer.score(chunk))
            now = self.clock()
            if self.last_score >= self.threshold and now >= self._quiet_after:
                self._wake(now)
                woke = True
        return woke

    def _wake(self, now: float) -> None:
        self._quiet_after = now + self.refractory_s
        self._open_until = max(self._open_until, now + self.follow_s)
        self._hold = self._speaking  # woke mid-sentence: the sentence is in
        self._extend = True
        self._mark = True
        reset = getattr(self.scorer, "reset", None)
        if reset is not None:
            reset()

    # -- what goes -----------------------------------------------------

    @property
    def open(self) -> bool:
        return self._hold or self.clock() < self._open_until

    def speaking(self, on: bool) -> None:
        """The segmenter's detector. Speech that starts while the gate is open
        holds it open however long it runs; speech that starts while it is
        closed opens nothing."""
        on = bool(on)
        now = self.clock()
        if on and not self._speaking:
            self._hold = now < self._open_until
        elif self._speaking and not on:
            self._ended_held = self._hold
            if self._hold and self._extend:
                # The wake's sentence just ended: the follow-up window counts
                # from here. Only that one: later sentences add nothing.
                self._open_until = max(self._open_until, now + self.follow_s)
                self._extend = False
            self._hold = False
        self._speaking = on

    def admit(self, segment) -> bool:
        """A segment closed. True if it may be sent; otherwise it is kept for
        ``late_s`` in case the wake word fires just after, then forgotten."""
        now = self.clock()
        ended_held, self._ended_held = self._ended_held, False
        if self.open or ended_held:
            # Deliberately no extension here: the room talking does not keep
            # the gate open, only JARVIS answering does (activity()).
            self._last_sent = now
            self._late = None
            return True
        self._late = (segment, now)
        return False

    def take_late(self):
        """After a wake: the segment that closed just before it, if recent."""
        late, self._late = self._late, None
        if late is None or self.clock() - late[1] > self.late_s:
            return None
        self._last_sent = self.clock()
        return late[0]

    def marked(self) -> bool:
        """Is the segment about to be sent the one the wake word was in?
        True once per wake."""
        mark, self._mark = self._mark, False
        return mark

    def activity(self) -> None:
        """JARVIS finished saying something on this edge. The follow-up
        window starts now if the gate is open or JARVIS is answering what it
        sent; an announcement out of the blue opens nothing."""
        now = self.clock()
        if now < self._open_until or now - self._last_sent <= self.answer_s:
            self._open_until = max(self._open_until, now + self.follow_s)

    def listen(self, seconds: float) -> None:
        """The brain asks: JARVIS just announced something here, so take the
        answer without the wake word, for at most ``LISTEN_MAX_S``."""
        seconds = max(0.0, min(float(seconds), LISTEN_MAX_S))
        self._open_until = max(self._open_until, self.clock() + seconds)

    def close(self) -> None:
        """The brain's conversation is over."""
        self._open_until = 0.0
        self._hold = False
        self._extend = False
        self._ended_held = False
        self._mark = False
        self._late = None
        self._last_sent = float("-inf")
