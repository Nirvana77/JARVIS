# Milestone 11: JARVIS in every room (the laptop and the Fedora PC as open mics)

**Asked for:** 2026-12-13, by the owner: *"why cant we have the Fedora, laptop
and the RP run the same network with the JARVIS edge … so that i can have
JARVIS in all my rooms with the devices i have?"* Then: *"Make the laptop and
the fedora the primary targets. It uses them as an open input and have the k3s
as the CPU work horse for anything. The laptop is mainly sitting in the living
room on the workbench … because it is always on."*

| | Decision |
|---|---|
| First room | **The laptop, living room** (on the workbench, always on). Built and accepted there first. It runs **Ubuntu 24.04.5** (not Fedora, as first assumed): hostname `kevins-Laptop`, Wi-Fi `wlo1`, 192.168.1.243. It reaches jarvis-lb on 30765 through the rp4 gateway (Twingate off at home, as designed). |
| Second room | **The Fedora PC, the office.** |
| "Open input" | The mic is **always open**: nobody presses anything, and the edge starts on boot. What it hears stays on the machine until **"Hey Jarvis"**, detected on the machine itself (part B). |
| The work | **k3s does the heavy lifting**: transcription and speech run as pods (part A), the reasoner stays on the cluster's GPU Ollama. The laptop and the PC only run the edge: a mic, a speaker, a wake word. |
| Later rooms | A spare Pi, the M10 Voice PE: they join the same multi-room brain (part C), so nothing here is laptop-specific. |

## What exists, and what is missing

`python -m jarvis edge` already runs on a Linux laptop or desktop: a mic, a
speaker, a socket, one device token each. Three things keep it from being
"JARVIS in every room":

1. **The brain serves one edge at a time.** Several can connect, but
   `RemoteLink` has one active device: a second one speaking drops the
   first's unanswered turn, and the tools take whichever session comes first
   (`jarvis/remote/server.py`, "one edge per brain").
2. **The edge has no wake word.** In ByName mode it transcribes everything it
   hears and acts only on "Jarvis". Fine for the watch's short sessions,
   wrong for two mics open all day next to a TV.
3. **Nothing decides which room answers**, and nothing knows which room the
   owner is in.

## Parts, in build order

### A. k3s as the workhorse: whisper and voder as pods

- `jarvis-whisper` and `jarvis-voder` (the existing `services/whisper` and
  `services/voder`, unchanged) as Deployments in ns `jarvis`, ClusterIP
  services plus NodePorts the dev brain can reach. The pod brain and the dev
  brain both point `[whisper] url` / `[voder] url` at them, with
  `autostart = false`, so neither brain starts its own copy any more and both
  share one warm model.
- **Placement**: the new CPU server when it joins the cluster
  (`nodeSelector`). Until then, `kevin-ai`'s node (16 cores), **never
  k3s-master** (4 cores, the control plane) or the workers (2–3 cores, 8 GB).
- Whisper on CPU: `base.en` (415 ms against `small.en`'s 1050 ms on the same
  clips, identical transcripts, M3 notes). Two replicas once the CPU server
  is in, so two rooms talking at once don't queue.
- The same pods later get a Wyoming front for the M10 Voice PE pipeline, so
  there is one STT and one voice for every room.
- `check_setup.py` and `serve`'s startup line say which whisper/voder the
  brain uses, local or the cluster's.

### B. "Hey Jarvis" on the edge (open mic, nothing sent before it)

- openWakeWord's `hey_jarvis` model on the edge machine: a few percent of one
  laptop core, 16 kHz frames from the mic the edge already opens.
- **Until the wake word, nothing leaves the machine**: no audio to the brain,
  no transcription. After it: the segment (the existing VAD in
  `audio/segment.py`) goes to the brain as today; then the follow-up window
  stays open without a second wake word, as on the watch.
- A short earcon on the edge's speaker when it wakes, so you know it heard.
- **Its own echo**: the wake detector is paused while the edge plays, and
  PipeWire's `module-echo-cancel` is recommended on both machines (the edge
  already takes a PipeWire node: `input_pipewire_node`), so "stop" still works
  while JARVIS talks (the M3 barge-in).
- The edge stays light for the Pi: openWakeWord is an **optional** install
  (`requirements-edge-wake.txt`) imported only when `[edge] wake_word` is set.
  `tests/test_edge_imports.py` keeps checking that the edge imports neither
  it nor anything heavy **without** that setting. That test changes to allow
  it behind the flag, and that change is named here on purpose: the test's
  point, a Pi with no wake word must still run, still holds.
- New `[edge]` keys: `wake_word = "hey_jarvis"` (empty = today's
  behaviour), `wake_threshold`, `room` ("living room", "office").

### C. A brain for several rooms at once

- **One conversation at a time, owned by the room that woke it.** The turn
  loop stays single (one orchestrator, one NLU, no interleaved turns); what
  changes is that a session belongs to the device that woke it, and its
  replies go back there and nowhere else.
- **Two rooms hear one "Hey Jarvis"** (the PC's mic picks you up through the
  door): every wake carries its score and level; the brain takes the best
  within 400 ms and tells the others to stand down silently.
- **A wake in another room mid-conversation**: that room hears "One moment,
  sir," and its turn runs right after, rather than being dropped as today.
- **The tools that assumed one edge** (`notify`, `power`, firmware, the
  edge-declared tools) name their device: the watch for the watch's tools,
  the room's edge for "turn it up". `next(iter(self.sessions...))` goes away.
- **Short-term memory per room** comes from the existing per-device memory
  (`core/memory.py`): "what did I just ask" is answered per room.
- **Threads**: no thread per edge. The sessions are asyncio tasks; the count
  must stay flat as edges connect, disconnect and reconnect (checked).

### D. Where the owner is, and where JARVIS speaks first

- **The room**: the last edge woken, plus the Fedora PC being in use (its
  session unlocked and not idle, from logind's `IdleHint`, sent by the edge)
  means the office. Stale after 30 min.
- **M9's announcements follow you**: an alert is said in the room you are
  in: the office → the PC's edge, the living room → the Nest (better speaker)
  or the laptop if the Nest is busy. The bike alarm still goes everywhere.
- **M9's "explain it"**: after an announcement on an edge, its follow-up
  window is open, so "explain it" or "silence it" works without the wake
  word. This is the follow-up M9 could not do on the Nest.
- The PC being in use also counts as "busy" for M9's break logic only if
  you choose that (open question 3); by default it doesn't, or nothing would
  ever be said in office hours.

### E. Running for good on the two machines

- A `systemd --user` unit (`services/edge/jarvis-edge.service`), started at
  login, restarted on failure, reconnecting with backoff (already in the
  edge).
- Each machine gets a device token in `JARVIS_EDGE_TOKENS` (`livingroom`,
  `office`) and in its own `.env`; the brain URL is the LAN one
  (`ws://192.168.0.10:30765`, jarvis-lb), never the public tunnel.
- The laptop must not sleep (lid closed on the bench): logind
  `HandleLidSwitch=ignore`, and its mic stays on with the lid closed (checked
  in the spike, some laptops cut the internal mic).
- The Fedora PC is the Fedora session's machine: it installs and tests there,
  over `hc`, as for the rp4.

### F. Privacy, stated plainly

- Before "Hey Jarvis", audio never leaves the machine and is never written
  to disk. After it, it goes to the brain and to whisper in the cluster, **all
  on the owner's machines**, and nothing is kept.
- "Turn off the mic" (an existing mode command) still works per room, and a
  muted room says so on its earcon.
- A guest in the living room can wake it. That is the cost of an open mic;
  the guarded actions (teaching, removal, permissions) already ask before
  doing anything.

## Status

**Part A live (2026-12-17).** `jarvis-whisper` and `jarvis-voder` are
Deployments in ns `jarvis` (k8s repo `Jarvis/prod/60-speech.yaml`, ingress
only from the brains: `70-speech-networkpolicy.yaml`), both on `kevin-ai`.
The pod brain uses their service names, the dev brain their ClusterIPs (the
DNS names do not resolve on the host); both have `autostart = false` and log
"adopting it" at startup. Changed from the plan, with the owner:

- **Whisper stays on the GPU** (`small.en`, CUDA, ~80 ms a sentence), not
  `base.en` on the CPU node: on the GPU it costs almost no CPU, so there was
  nothing to move. The brain pod gave its time-sliced GPU slot to this pod and
  no longer runs on the `nvidia` runtime.
- **Voder stays on kevin-ai, not `cpu-worker-3`.** Measured on the same three
  sentences, Piper took 197/370/669 ms on cpu-worker-3 (6 vCPU Xeon Silver
  4208, a VM sharing its ESXi host) against 62/117/249 ms on kevin-ai (Ryzen
  7700X), and every sentence JARVIS says waits on it.
- **What did move to `cpu-worker-3`: buildkitd** (k8s repo `BuildKit/`), the
  image and watch-firmware builds, which are background work. Its cache
  started cold there (`buildkit-cache-cpu`); the old one on kevin-ai is kept
  until builds there have proven themselves.
- One replica each: two rooms talking at once queue on one model. Not seen to
  matter yet.

**Laptop prepared (2026-12-13, by the Fedora session):** the repo on
`develop`, the edge venv (numpy, sounddevice, websockets) and `libportaudio2`
via apt. The `livingroom` token is in its `.env`, copied over SSH and never
printed (the brain already knew that device id, so the brain needed no
change). `[edge]` points at `ws://192.168.0.10:30765`. The lid is set to
ignore (a logind drop-in, plus GNOME's `sleep-inactive-ac-type` set to
`nothing`), and `module-echo-cancel` loads and unloads cleanly. **The mic
level is hot**: about −9 dBFS steady with clipping peaks, with Capture and
Internal Mic Boost both at +30 dB (maxed). Not changed yet; the owner listens
first. Clipping hurts both the wake word and Whisper, so the boost probably
comes down. Still to do with the owner there: the lid-closed recording and the
sofa test. **The edge is installed but not running, and not enabled at boot**
until part B is on the laptop.

**Part B built** on branch `m11-wake`. What it does is in
`jarvis/remote/wakegate.py`; the decisions made while building it:

- **The wake word is not the address.** On Piper's alan voice, openWakeWord's
  `hey_jarvis` scored 0.98–0.99 on the wake word, 0.01 on ordinary talk and
  0.05 on "Jarvis" without "hey", but **0.82–0.88 on "Hey Travis, could you
  pass me the remote?"**. So a woke segment still needs the name in its
  transcript for the brain to act on it (the brain logs "woke … but not
  addressed (a false wake?)"). The wake word decides what leaves the room;
  the name decides what JARVIS does. A false wake costs one transcription.
- **The room talking does not keep the gate open; only JARVIS answering
  does.** The first end-to-end run used a 12 s window that every sent segment
  restarted. Overheard talk then held the gate open, and the brain answered
  it. Now the window is `wake_follow_s` = 8 s after the wake word or after
  JARVIS's last answer, below the brain's own 10 s `follow_up_s`, so the
  brain's `standby` decides when a conversation is over.
- Before the wake word not even `speaking` is sent. A segment that closed up
  to 1 s before the wake fired ("Hey Jarvis" said alone) is still sent.
- The edge fails closed: a wake word it cannot load stops it with a message,
  and never falls back to sending everything.
- openWakeWord is optional (`requirements-edge-wake.txt`) and imported only
  when `wake_word` is set (`tests/test_edge_imports.py` checks both).
  onnxruntime runs single-threaded there (openWakeWord's `ncpu=1`), so no
  thread pool.

Verified: 31 new tests; the full suite at 1380 passed, 2 skipped. The
end-to-end dry-run used the real `Edge`, the real model, the real segmenter
and the real websocket, against a real `serve` with real Whisper (`base.en`,
CPU); only the sound card was replaced, by Piper recordings played in real
time. "Hey Jarvis, what time is it?" was answered 1.4 s after the speech
ended. After `standby`, room talk sent nothing at all. "Hey Jarvis." alone,
then a follow-up without it, was answered. The brain's threads were flat (68
→ 68), and the edge ended with only its main and asyncio threads. Not yet: a
real mic in the real room (the laptop), and an evening of TV for false wakes.

**Part C built** on branch `m11-rooms` (multi-room core). It was found
when the laptop's edge got a kick loop: the brain refused a second device
while the watch was connected. Now:

- Every authorised edge stays connected, and **one holds the floor** (the
  conversation). Whoever speaks while JARVIS is idle takes it. The first
  device to connect holds it until then, so the watch alone behaves exactly
  as before.
- **A room that speaks while another holds the floor** says nothing for
  `ECHO_S` (2 s), then hears "One moment, sir." and is answered when the
  floor is free (it gives up after 90 s).
- **One "Hey Jarvis" heard by two rooms is one turn.** Two rules, both
  measured against the tests' races: the same words from another room within
  2 s, or anything from another room within 2 s of a room taking the floor by
  speaking.
- **A room without the floor cannot disturb the holder's conversation**:
  its `speaking`, Whisper-in-flight, `interrupt` and `playbackDone` touch
  only itself, and the holder's open window does not let it skip the name.
- **Tools go to the device that declared them** (notify, the power log, the
  watch's tools, OTA to the device that can flash itself).
- **The watch is optional, and no room takes the others down** (asked for
  by the owner: "the watch is a low power device … if one mic quits it does
  not take the whole system with it"). A device that joins while another
  room holds the floor is told `idle`, never `standby`, which is what the
  watch powers down on. When the holder leaves (the watch powering down, or
  out of range), its turn ends, a waiting room gets its turn, and once JARVIS
  is idle the floor goes to the device connected longest (the always-on
  laptop), so a background job's line still has somewhere to go. "One
  moment, sir." failing to speak never drops the request behind it.
- The simultaneous-wake rule in part C's plan ("best score within 400 ms")
  became the simpler first-admitted-wins rule above. Revisit if the PC and the
  laptop often both hear one wake word and the wrong one answers.

Verified: 15 new tests (`tests/test_rooms.py`), full suite 1396 passed,
2 skipped. Two old tests changed on purpose, because both pinned the
pre-M11 design: "a second device is refused" (now: welcome, still with its
own token) and "the edge requirements are exactly three" (now four, with
python-dotenv). Dry-run: a real `serve` with real Whisper and two real
edges (livingroom with the wake word, watch by name), with Piper recordings
for both mics. Both stayed connected. The watch asking mid-conversation got
"One moment, sir." and then its answer 3 s after the living room's standby.
One "Hey Jarvis, open GitHub" fed to both rooms at once got one answer. The
brain had 66 threads at the end, in line with part B's 68.

**The laptop is live (2026-12-13).** Part C was merged (`865e1a2`) and the
laptop runs the edge as a `systemd --user` service (linger on, so it starts
at boot without a login), connected alongside the watch with no kick loop.
The first sofa test failed: no wake at all. Measured over SSH, the cause was
the mic: with Internal Mic Boost +30 dB and Capture 100%, a **silent** room
recorded at −8 dBFS and clipped, so speech could not rise above the
amplified noise. At boost 0 dB and capture 70% (+15.75 dB), the quiet room is
about −54 dBFS. That level is saved (`alsactl store`), and `navanda` is in the
`audio` and `video` groups so the service keeps the mic (and the camera)
after logout. **Then the owner said "Hey Jarvis" from the sofa and from the
far end of the room, and it worked.** Reach the laptop as
`ssh navanda@192.168.1.243` from kevin-ai. Its path to the brain runs through
kevin-ai's Twingate connector (a restart of the connector drops it for one
reconnect).

**Known issue #22, fixed (2026-12-14), before part D.** The two full-pipeline
tests in `tests/test_text_io.py` ran on the checkout's own `data/` (on the
owner's machine, the pod's): they trained the NLU there, appended to the
interaction log and called Wikipedia. They now use a tmp data dir with a
model trained once per module, and a faked `search`. A third test checks that
a conversation writes only under the test's data dir. With that, the suite
is safe in a worktree that links the real `data/`.

**Part D built** (2026-12-14) on branch `m11-follow`: alerts follow you.

- **The room** is the last edge spoken to (an addressed turn), for 30 min
  (`RemoteServer.owner_room`, `ROOM_STALE_S`). A push-to-talk device (the
  watch) is something carried, not a room; a device that went away is no
  room. The Fedora PC's "in use" signal from the plan is not built: the
  Fedora PC is going offline.
- **Where it is said** (`Announcer`): the room's speaker when `[home]
  room_speakers` names one (the living room: the Nest, the owner's default
  in M9), otherwise the room's own edge (`announce_in`, refused if JARVIS is
  mid-conversation there). No room known, or the room cannot take it: the
  default speaker, as M9 did. The motorcycle alarm goes to every speaker
  once, every room without one, and the watch.
- **The follow-up**: after an announcement the room's edge gets a `listen`
  event and opens its wake gate for `FOLLOW_UP_S` (10 s; the edge caps it at
  `LISTEN_MAX_S`, 15 s, and chimes, so the brain can never hold a room's mic
  open quietly). When the line was said on the edge itself, the gate opens
  only once it has played. The brain takes what that room says until then
  as addressed.
- **What to say then**: two new skills. `explain_that` ("explain it", "tell
  me more", "what does that mean") says what the source said: an alert's
  `description` annotation, cybernews's summary and CVEs. Nothing is made
  up and Claude is not asked. `silence_that` ("silence it", "mute that")
  keeps that alert name or product to itself for 24 h; it still goes to the
  digest, and the motorcycle alarm cannot be silenced. Both are about what
  was said in the last 15 minutes (`last_said` in the shared state).
- Not done: cybernews's own CVE explanation (`/explain`, made by Ollama)
  behind "explain it". The summary is what `/api/stories` carries; the CVE
  explanation needs a JSON endpoint in cybernews first.

Tests: `tests/test_follow_you.py` (30). Suite: 1431 passed, 2 skipped. The
text dry-run on a freshly trained model (tmp data dir): "explain it", "tell
me more about that" and "what does that mean" → `explain_that`; "silence
that alert" and "mute that" → `silence_that`; "not now", "be quiet for an
hour", "you can talk again" still → `quiet_time`; threads 1 before and
after.

## Spike first (half a day, on the laptop)

- Run today's edge on the laptop against the dev brain: does the mic work
  with the lid closed, how much noise, how far away.
- `hey_jarvis` false wakes over an evening with the TV on, and misses from
  the far side of the room. If false wakes are bad: a higher threshold, or a
  verifier model trained on the owner's voice (openWakeWord supports one).
- Whisper on CPU in a pod: the time from the end of speech to the first
  sound. **Budget: 2 s.**

## Verification

Tests first, with fakes for the edges and the wake detector:

- Wake: no frame reaches the socket before a wake; after one, the segment
  does; a wake while the edge is playing is ignored; no wake word configured
  means exactly today's behaviour.
- The edge import graph: without `wake_word`, openWakeWord is not imported.
- Multi-room: two wakes within 400 ms → the better one owns the
  conversation and the other is told to stand down; a wake in room B during a
  conversation in room A gets "One moment" and then its own turn; replies
  never cross rooms; a room disconnecting mid-turn ends only its
  conversation.
- Tools: `notify` and the edge tools address the right device with three
  connected.
- Attention: the announcement goes to the room the owner is in; the bike
  alarm goes everywhere; "explain it" after an edge announcement works with
  no wake word.
- Threads: flat across connects, disconnects and 50 turns from two rooms.

Dry-run on the real machines (CLAUDE.md step 4):

- "Hey Jarvis, what time is it" from the sofa: answered from the laptop in
  ≲ 2 s;
- the same from the office: answered by the PC, not the laptop;
- both rooms at once: one answers now, the other after "One moment";
- a test alert while in the office: said there, then "explain it";
- an evening of TV: the false wakes counted;
- the brain's and both edges' thread counts after a day.

## Open questions for the owner

1. **The laptop**: *answered 2026-12-13*: it runs **Fedora** (same setup as
   the PC: PipeWire, `systemd --user`, the same install steps for both) and
   **its internal mic is fine**, so there is no extra hardware. Still open:
   its hostname, and how I reach it to install the edge (SSH over the LAN,
   or Twingate).
2. **The Fedora PC**: what mic does it have (webcam, headset, desk mic)? A
   headset only hears you while you wear it.
3. Should the PC being in use count as "busy" (alerts wait), or only mean
   "the owner is in the office" (the default)?
4. **In the living room, who speaks when JARVIS speaks first**: the Nest (the
   better speaker, pauses your music) or the laptop? Answers to "Hey Jarvis"
   always come from the laptop.

### Part D, live (2026-12-14): the laptop answered the Nest

First live run: the welcome-back line and a security story were announced
back to back on the Nest. Music Assistant's `play_announcement` returns once
the line has played, so the first line's window opened on time, but the
second line then played into it. The laptop heard "security story about
Microsoft 365", took it as an answer, and said the security news itself.
Fixed on `m11-echo`:

- `RemoteServer.speaking_in(room, text)`: the announcer calls it before the
  room's speaker plays a line. It shuts the room's follow-up window until
  `listen_in`, and keeps the text for two minutes.
- `is_echo`: in the window, a transcript made mostly (60 %, at least three
  words) of a recent announcement's words is the speaker heard back, not an
  answer. "Explain it" and "silence that story" share a word at most. The
  name still works as always.

### An answer within 10 seconds (2026-12-14, the owner's rule)

The owner: answers took far too long. Every wait in a turn had its own
limit, and they added up. The transcript hold could run 20 s from the last
fragment, re-armed by each one, so with the Nest or a TV talking it had no
upper bound. Then the mishearing guess (8 s), reasoning (15 s) and the
persona's rewrite (30 s, never set). Behind those, the cluster's Ollama
runs one request at a time, and another app sends it 10-15 s requests.

Fixed on `answer-in-10s`:

- `[addressing] max_hold_ms = 4000`: the hold ends at most 4 s after the
  first words arrived, however noisy the room.
- `[reasoner] answer_within_s = 10`: one deadline per turn, counted from
  when its first words reached the brain (`RemoteLink.turn_started`).
  `Reasoner.deadline` gives every Ollama call only what is left, minus 1 s
  to say the answer. Out of time, the plain line is said.
- Dry run against an Ollama that never answers: an unclear sentence got
  "didn't catch that" in 8.3 s (before: up to 53 s plus the hold). Against
  the live one: 0.8-2.6 s.

Not covered: a skill's own network call (Wikipedia, the cluster) still has
its own timeout. A request made while another room holds the floor waits,
but JARVIS says "One moment, sir" first.

### Thinking aloud (2026-12-14, the owner's idea)

The owner: asked "what is next in my calendar", JARVIS should say at once
what it understood and what it is doing ("Your next appointment, sir. Let
me look at the calendar."), work meanwhile, and keep talking until the
answer is ready, "so that the user doesn't think he didn't answer because he
didn't know".

- The work starts with the turn. If no answer is out `[persona]
  ack_after_s` (0.4 s) in, JARVIS says an **opening line**. The local
  reasoner writes it in the persona's voice, in parallel with the work, and
  it is used if it arrives within `ack_timeout_s` (0.9 s). Otherwise the
  plain `thinking` line ("Let me see, sir.") is said. Only a skill's request
  is restated, never what the NLU could not place, and never a dialog.
- The owner, then: the opening is a **funny remark on the request, as the
  character the persona is based on would say it**. The prompt carries the
  persona's character and 8 of its own lines (from the films) nearest the
  request (`Persona.voice_prompt`). No limit on its words or on how long it
  takes to say; it is asked to be short, and an essay is cut to 5
  sentences. The limit is on how long it takes to *write*: 1.5 s into the
  turn (`ack_timeout_s`), else the plain line. An answer ready first is
  never held back for a remark. Markdown in it is not read out.
- An opening line must not answer: one with a number the user did not say,
  that says it is done ("I have noted …", seen live), or that trails off
  ("how very..."), is thrown away for the plain line.
- Then a `still_thinking` line ("Still looking, sir.") after every
  `still_every_s` (3 s) of silence, never the same one twice running, at
  most 8, until the answer.
- The answer follows as soon as it is ready, never over a line being said
  (one speech lock). None of these lines is part of what the turn said
  (memory, the interaction log). A quick turn says only its answer.

Dry run, live Ollama, skills slowed (the remark in the character's voice,
written in 0.5-0.8 s):
- "search jupiter": "A most peculiar query, sir. One might assume a planet
  is sufficiently explored by now." at 0.7 s, the answer at 1.4 s.
- "note that i need more coffee": "Sir, I daresay you'll be the first to
  admit that caffeine is rather overrated." at 0.7 s, "Nearly there, sir."
  at 3.9 s, "Noted, sir." at 5.2 s.
- "search black holes": the remark was not written in 1.5 s, and the answer
  was ready at 1.45 s anyway: the answer alone.

The first version, before the remark (a restatement):
- "what time is it": the answer at 0.01 s, nothing else.
- "search black holes" (2.5 s): "I understand, sir. Let me retrieve the
  information on black holes…" at 0.8 s, the answer at 3.3 s.
- "note that the dentist is on friday" (8 s): "Let me add a note about the
  dentist appointment on Friday." at 0.5 s, "Bear with me, sir." at 3.7 s,
  "A moment longer, sir." at 6.9 s, "Noted, sir." at 8.2 s.

### A pause ends with the wake word (2026-12-14, the owner's rule)

The laptop paused itself ("pause input", three times in a day) and then
dropped everything said to it, wake word and all, until someone said
"resume input". The owner: "remove the resume input keyword completely and
have only the wake word as the true thing".

- There is no resume phrase any more ("resume/continue/unpause input",
  "start/continue listening" are gone).
- A deliberate call ends a pause and is answered in the same breath: the
  edge's wake word (even when Whisper wrote "Hey Travis", whose "hey <word>"
  is then dropped as the wake phrase), a push-to-talk hold, or, on an edge
  with neither, the name. The mode from before the pause comes back.
- Whisper's vocabulary hint was "Jarvis. Hey Jarvis. Pause input. Continue
  input. …". Whisper can write its prompt out on quiet or unclear audio, a
  likely source of the pauses nobody asked for. It is now only the name.
- "Pause input" itself still works, on purpose.
- The laptop's `[edge.segment] min_floor_db = -55` (its own config.toml,
  not the repo): its quiet mic put the speech bar below the room's noise,
  and noise held the wake gate open (a 14.5 s segment of nothing).
