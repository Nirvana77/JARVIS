# Next steps: where JARVIS stands, and what comes next

Written 2026-12-13, at the owner's request, so the work can be picked up in a
couple of days. Update this file when an item is done or the order changes.

## Where things stand (2026-12-13)

**Live:**

| What | Where | Plan / outcome |
|---|---|---|
| M9 stage 1: JARVIS speaks first. Alarm-stack alerts and cybernews stories are announced on the Nest Mini while the owner's phone is on the home WiFi; the bike alarm interrupts everything. | the brain (pod + dev), cybernews `4c2f1d4`, alarm-stack `78629e5`, k8s `0619035` | `milestone-9-screen-and-security-news.md`, `milestone-9-stage-1-outcome.md` |
| M11 part B: "Hey Jarvis" on the edge; nothing leaves the machine before it. | `develop` `86919a7` | `milestone-11-jarvis-in-every-room.md` |
| M11 part C: several rooms on one brain, one holds the floor; the watch is optional, and one device leaving takes nothing with it. | `develop` `865e1a2` | same |
| **The living-room laptop** (`kevins-Laptop`, Ubuntu 24.04, static 192.168.1.243) as the `livingroom` edge, wake word on, starting at boot. The owner tested "Hey Jarvis" from the sofa and from the far end of the room, and it worked. | `ssh navanda@192.168.1.243` from kevin-ai; `systemctl --user status jarvis-edge`; `journalctl --user -u jarvis-edge` | M11 "Status" |

**How to reach things:**

- The laptop: `ssh navanda@192.168.1.243` (kevin-ai's key is authorised,
  passwordless sudo). Its link to the brain runs through kevin-ai's Twingate
  **Connector** (Docker `twingate-interesting-longhorn`, updated 2026-12-13).
  Restarting the connector drops the laptop for one reconnect.
- The Fedora PC is going offline. Its Claude session (`fedora/t28`) did the rp4
  and laptop setup; don't count on it. herdr: Fedora knows the laptop as machine
  `workstation`; kevin-ai has no herdr entry for the laptop, so use SSH.
- **The laptop's mic gotcha:** Internal Mic Boost must stay at **0 dB** with
  Capture at 70% (saved with `alsactl store`). At +30/+30 dB a silent room
  saturates and the wake word never fires.

**Open branches:** only `m10-plan` (the Voice PE plan). Everything else is
merged and its worktree removed.

## The agenda, in the suggested order

### 1. Checks that need no work, only living with it

1. **An evening of TV with the laptop listening.** Does JARVIS ever wake when
   nobody said "Hey Jarvis"? Look for `segment … (woke)` in the laptop's
   journal (run with `-v`), or turns from `livingroom` in the brain's log.
   Raise `[edge] wake_threshold` (0.5) only on that evidence. Measured: "Hey
   Travis" scores 0.82–0.88, but the brain still needs the name in the
   transcript, so a false wake costs one transcription and nothing else.
2. **M9 welcome back:** leave home with the phone (WiFi off for more than
   2 min), come back, and JARVIS should say what is still wrong first, then
   what came and went. Not yet seen live.
3. **A real alarm-stack alert:** the path is proven with a test alert; the
   next real one is the real test. Check the brain's log for `attention: said`.

### 2. Build next: M11 part D, alerts that follow you (recommended)

Announcements are said in the room the owner is in (the last edge woken; later
the camera), on the laptop at the bench rather than always on the Nest. After
an announcement on an edge, its follow-up window is open, so "explain it" and
"silence it" work without the wake word, which the Nest cannot do. The bike
alarm still goes everywhere. Design in M11 § D. Open choice (M9 "Things to
ask", 11): in the living room, the Nest (better sound, pauses the music) or
the laptop for announcements.

### 3. M11 part A: speech on the k3s workhorse

`jarvis-whisper` and `jarvis-voder` as pods in ns `jarvis`, shared by both
brains (`autostart = false`). On kevin-ai's node until the CPU server joins;
never on k3s-master or the small workers. M11 § A. Ask first: start now, or
wait for the CPU server? (M9 "Things to ask", 14)

### 4. JARVIS's eyes: the camera milestone

The owner's answer (2026-12-13): *"Help JARVIS understand. It has the ears,
mouth and a brain; the camera is the eyes."* The camera is a sense, not one
feature. The laptop's webcam (`/dev/video0`) is ready (the user is in the
`video` group). **Before planning, ask the rest of M9 "Things to ask when
starting this project", 2 to 6:** which cameras, when he looks, whether clips
are kept, privacy, the bike.

### 5. M9 stage 2: the screen

The desktop agent and the observer. First question (M9 "Things to ask", 7):
which PC is watched, now that the Fedora PC is going away. Then the CPU
server (8).

### 6. Small fixes, any time (about half an hour each)

- **Known issue #22:** `tests/test_text_io.py` trains a model, writes the
  interaction log and calls Wikipedia in the checkout's `data/`. **Fix this
  before anyone runs the suite in the main checkout**, where `data/` is the
  pod's.
- **Known issue #21:** `serve` has no SIGTERM handler, so `kill` orphans its
  whisper and voder.

### 7. Waiting on the owner

- **M10, the Voice PE:** still wanted now that the laptop covers the living
  room? The plan is on branch `m10-plan` (worktree `../JARVIS-m10-plan`).
- **The office:** is there an office edge at all, now that the Fedora PC is
  going? (M9 "Things to ask", 12)

All open questions, with what is already known for each, are in
`milestone-9-screen-and-security-news.md` § "Things to ask when starting this
project".
