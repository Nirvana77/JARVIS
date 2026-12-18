# Milestone 12 — what the factory cannot build, Claude Code builds

The owner, 2026-12-15: "Can we make the learning connected to a Claude Code
instance? Like I did for the voice to text implementation for Claude Code
sessions on the Fedora PC." (`~/git/claude-voice` there: the headset is the
edge, a Claude Code session in a herdr terminal is the brain.)

The skill factory writes one small module in one shot, with no tools, no
network and no secrets (M2, M7). It says no to anything that needs more —
"learn how to check my calendar" came back "I have no access to your
calendar, sir". A Claude Code session can do what the owner would do at the
keyboard: wire a calendar into JARVIS, add a builtin, change config, ask
which calendar.

## Decisions (the owner, 2026-12-15)

1. **When**: only when the factory declines (`CANNOT:`). A small skill
   ("roll a die") stays fast and automatic.
2. **How far**: the session merges into `develop` and pushes itself, which
   redeploys the pod. Nobody reviews it first. (This is the one place the
   "merging is the owner's call" rule in CLAUDE.md is lifted, by the owner.)
3. **Talking**: through JARVIS. Its questions are asked, and its progress
   and result spoken, in the room the request came from; the owner's spoken
   answers go back into the session.

## Shape

```
"learn how to check my calendar"
  → factory: CANNOT (needs a credential)
  → brain: POST bridge /jobs          "That one is beyond my workshop, sir. I've handed it to Claude Code."
  → bridge (kevin-ai, systemd --user): git worktree + branch learn-<slug> from develop,
        data/ copied (models hard-linked), hc run --bg claude in it
  → session: tests, code, suite, dry-run; asks with `owner ask "…"` (blocks for the answer)
  → brain: long-polls the bridge; a question is a background question at the next
        safe point for the device that asked; the answer goes back
  → session: merge --no-ff into develop, push (the pod redeploys), `owner done "…"`
  → brain: "Claude Code has finished, sir: …"
```

### The bridge — `services/claude-bridge/serve.py`

Like whisper and voder, a service that does not import `jarvis`: stdlib
only, run on the machine that has Claude Code and herdr (kevin-ai), as the
owner's user, from the main checkout. Port 8767.

- Brain side, bearer `JARVIS_BRIDGE_TOKEN` (`.env` on both ends and the pod's
  Secret): `POST /jobs`, `GET /jobs` (open jobs, for a brain that restarted),
  `GET /jobs/<id>/events?after=N&wait=S` (long poll), `POST /jobs/<id>/answer`.
- Session side, a key per job that only that session is given
  (`JARVIS_BRIDGE_KEY` in its environment): `ask` (blocks until answered),
  `tell`, `done`, and the Stop hook's `stopped`. `services/claude-bridge/owner.py`
  is the session's command for them.
- One job at a time, `--max-per-day` (3). State in
  `~/.local/state/jarvis-bridge/jobs.json`, so a restart forgets nothing.
- The session ending a turn without `done` (the Stop hook) is a question to
  the owner too: its last message's first paragraph, and the answer is typed
  into the session (`hc send`).
- When a job ends, its terminal is closed and the worktree removed if it is
  clean; otherwise it is left and the event says so.

### The session's brief

Its task, how it was asked, why the factory declined; CLAUDE.md applies
(tests first, the full suite, a dry-run, thread counts, commit as the
owner); talk only through `owner ask/tell/done` — one short spoken sentence,
no paths, code or URLs; never put a secret on a command line, in a commit or
in a question; merge with `Merge branch '<branch>': <summary>` and push to
`develop` only, never force. Runs with `--permission-mode bypassPermissions`:
there is nobody at its screen to press a key.

### The brain

`[claude_code] enabled / url` in config.toml; off by default. A decline
becomes a hand-over when it is on and the bridge answers; otherwise the old
"I can't learn that one, sir" stands. The follow-up is a task per job, kept
across restarts (`GET /jobs`); each long poll is one `asyncio.to_thread`.
Background questions get a free-text kind beside M2's yes/no.

## Verification

- A declined build with the bridge on: no "I can't learn that one"; the
  hand-over line instead; the bridge got the request, examples and reason.
- Bridge down or off: the old decline line, nothing else.
- A question from the session is asked at the next safe point, to the device
  that asked, and the spoken answer reaches the session.
- Progress and the result are notices for that device.
- A brain that restarts picks up an open job and does not repeat what it
  already passed on.
- Bridge: refuses without the token, and a session call without its key; one
  job at a time; the daily cap; `ask` blocks until answered; the brief
  carries the rules; state survives a restart.
- No thread is left behind by either.

## Its name (2026-12-16)

The owner's idea: JARVIS may call Claude Code something else, "Friday" say.
(It was Friday until 2026-12-18, then **Edith**: to the reasoner Friday is a
weekday, "what is the status of Friday?" was answered as one, and the Voice
PE's Whisper heard it as "the hell are you" and "trying they".)
`[claude_code] name` (default "Claude Code") fills `{name}` in the five M12
persona lines (`handed_over`, `claude_asks`, `claude_says`, `claude_done`,
`claude_failed`), and goes to the bridge with the job, whose brief then tells
the session that the owner calls it that. Only what is *said* changes: the
config section, the bridge, the token and the logs still say Claude Code.

## "How is it getting on?" (2026-12-16)

The owner can ask after the session: "how is Edith doing", "any news from
Claude Code", "how's the progress". Caught by name before the classifier
(`orchestrator._progress_asked`; the name is the owner's choice, so no model
was trained on it). The brain asks the bridge's `GET /progress` (bearer
token), which gives the running job, else the last one that ended in the past
day: what it is learning, minutes so far, the session's last `tell`, whether
a question waits for the owner or a dialog for a keyboard, and what is on its
branch (commits past develop and the last one's subject, or files changed
and not committed). Said as: "Edith is still learning to turn off all your
lights, sir, 12 minutes in. 2 commits so far, the last: …. Its last word: …"

## The owner decides, and can stop it (2026-12-18)

Seen live: "What is Edith doing?", asked a third time, was taken as the
question asked again (the M7 rule: the last answer must have been wrong),
skipped the name, and went to the reasoner, whose guess "learn what is Edith
doing" JARVIS built by itself; the factory declined, and the decline went
straight to Edith, who started on it. "Cancel the request, Edith." was not
understood, and the bridge had no way to stop a job anyway. The owner: "it
just sent it to Edith without even asking me", and asked for full control.

- **Nothing goes to Edith without a spoken yes.** A `CANNOT` now asks "I
  can't build 'check your calendar' myself, sir. Shall I hand it to Edith?",
  a background question at the next quiet moment, in its own task so the
  learning queue goes on. No answer, or anything but a clear yes, is no
  ("Very well, sir. I'll leave it."). This holds for requests the owner made
  and for builds JARVIS started itself.
- **"Cancel Edith"** ("cancel the request, Edith", "stop Edith", "tell Edith
  to stop", "Edith, stop", "call off Edith" …) withdraws an unanswered
  offer and cancels the running job: the bridge's `POST /jobs/<id>/cancel`
  kills the session, ends a question it is waiting on, and closes the job,
  keeping its worktree if it left changes there. "How is Edith getting on?"
  afterwards: "You stopped Edith learning to … ago, sir."
- **Asking about Edith again is just asking again**: the progress and cancel
  questions are never a retry.

The job that started it (`learn-what-is-edith-doing-7ad8`) was stopped by
hand before any of this existed; its uncommitted worktree is left at
`../JARVIS-learn-what-is-edith-doing-7ad8` for the owner to look at or
remove.

