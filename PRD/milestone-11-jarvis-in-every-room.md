# Milestone 11: JARVIS in every room (the laptop and the Fedora PC as open mics)

**Asked for:** 2026-12-13, by the owner: *"why cant we have the Fedora, laptop
and the RP run the same network with the JARVIS edge … so that i can have
JARVIS in all my rooms with the devices i have?"* Then: *"Make the laptop and
the fedora the primary targets. It uses them as an open input and have the k3s
as the CPU work horse for anything. The laptop is mainly sitting in the living
room on the workbench … because it is always on."*

| | Decision |
|---|---|
| First room | **The laptop, living room** (on the workbench, always on). Built and accepted there first. |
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
