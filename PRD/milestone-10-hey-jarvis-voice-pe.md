# Milestone 10: "Hey Jarvis" in the living room (Home Assistant Voice PE)

**Asked for:** 2026-12-13, by the owner, after the first announcement played
on the Nest Mini: *"Can we make so that the 'Hi JARVIS' works on the google
home?"* Then, given the options: *"plan the Voice PE route."*

| Question | Answer |
|---|---|
| Talk to JARVIS through the Nest Mini itself? | **Not possible.** Google keeps the Nest's mic and wake word. Conversational Actions ("Hey Google, talk to …") were shut down in 2023, and a Google routine can only trigger fixed phrases after "Hey Google". |
| The listener | A **Home Assistant Voice Preview Edition** (ESPHome, two mics, its own speaker and a 3.5 mm out, a hardware mute switch). **"Hey Jarvis" is one of its built-in on-device wake words** (microWakeWord). |
| The brain | JARVIS, unchanged: the same orchestrator, skills, memory and persona. The Voice PE is one more way in, like the watch. |

## The shape

```
"Hey Jarvis" ──► Voice PE (wake word on the device; nothing leaves the room before it)
                    │ audio, after the wake word only
                    ▼
               Home Assistant (rp4) — Assist pipeline "JARVIS"
                    │ STT: Wyoming faster-whisper ──► k3s, the CPU server (B)
                    │ conversation agent: the "jarvis" custom integration (D)
                    │        │ POST /converse {text, conversation_id} ──► jarvis-lb :30766 ──► the brain (C)
                    │        ◄── {speech, continue_conversation}
                    │ TTS: Wyoming Piper, voice en_GB-alan-medium ──► k3s (B): JARVIS's own voice
                    ▼
               Voice PE speaker (or the Nest, see the open questions)
```

Home Assistant does what it is good at: the wake word device, the audio
pipeline and the satellite. JARVIS does what it is for: understanding and
answering. The two meet at **text**, one turn at a time.

## Status

**2026-12-17: the device is set up, and part B is built** (branch
`m10-converse`).

- **The device**: the owner's Voice PE is on the home Wi-Fi, adopted in Home
  Assistant (ESPHome), area Living Room, firmware 24.10.15 → 26.9.0, wake
  word **"Hey Jarvis"**, assistant: the pipeline **"JARVIS"**.
- **Part A, changed**: the Wyoming services run on **kevin-ai**, not the CPU
  node (k8s repo `Voice/`): Piper took ~3× as long per sentence on
  cpu-worker-3, and every answer waits on it. `wyoming-whisper` (`base.en`,
  CPU, ~0.4 s) on NodePort 30300, `wyoming-piper` (`en_GB-alan-medium`,
  ~60 ms warm) on 30200; added in Home Assistant as two Wyoming
  integrations. The pipeline "JARVIS" uses them with Home Assistant's own
  conversation agent until part C replaces it.
- **Part B**: `POST /converse` on the hooks listener, token
  `JARVIS_CONVERSE_TOKEN`. The Voice PE is a **text room**
  (`RemoteServer.converse`, `TextConnection`): one turn of the real
  orchestrator as device `voice-pe`, its lines collected as text, taking the
  floor like any room (M11). Dry-run on the real brain (other ports, a copy of
  `data/`): the clock, the cluster status, a learned skill, a reasoner answer,
  and "turn of the lights" → "On or off, sir?" → "off" → "Did you mean
  'lights off', sir?" → "yes", each a `/converse` call with
  `continue_conversation` set while a question was open. 0.3–1.5 s a turn;
  the brain's thread count flat (65–68) across twelve turns.

Decided while building it:

- **The owner's success criterion: two devices in one room give one
  answer.** The laptop's wake word and the Voice PE's both fire on one "Hey
  Jarvis" (seen live on 2026-12-17: both answered). Of the two options the
  owner gave (ignore one, or combine the two microphones), **ignore one**:
  Home Assistant hands JARVIS the Voice PE's text, never its audio, so
  there are no two recordings to combine. Whichever copy reaches the brain
  first is the turn; the other is dropped without a word (no "One moment"
  either). The copies are compared without the address ("Hey Jarvis, turn
  off the lights" from the laptop, "turn off the light" from Home
  Assistant: `same_request`, plurals aside four words in five) and within
  `SAME_REQUEST_S` (6 s), because the Voice PE's copy comes later than the
  laptop's. **Changed 2026-12-18, after trying it live:** the two transcripts
  of one "Hey Jarvis" can differ entirely ("Cancel Edith." / "Can I sell
  Edith? Progress."), and a copy that did not match waited out the laptop's
  conversation and was answered 21 s later (once, after 25 s, with "One
  moment"). Now any request through or beside the Voice PE within
  `ONE_WAKE_S` (8 s) of another device hearing one is that request, and is
  dropped, whatever its words (`RemoteServer._one_wake`). Between two edges
  the words still decide. Tests: `tests/test_converse.py`, the last section. Still to check
  live, with both devices side by side.
- **No "thinking aloud" in a text room.** Home Assistant speaks only the
  final answer, where "Bear with me, sir." is just a prefix
  (`RemoteLink.wants_fillers`). A turn still running at 25 s answers "I'm
  working on it, sir."; what it says later is not delivered yet (known issue
  #24, part D).
- **No "One moment" either**: a request made during another room's
  conversation waits for the floor silently, and if it does not get it
  within the limit it answers that JARVIS is talking in another room, and
  is **cancelled**: nobody would hear it run later.
- **Part C, live the same evening**: the `jarvis` integration
  (`integrations/homeassistant/`) is installed on the rp4 and set up for the
  pod brain through jarvis-lb (`http://192.168.0.10:30766`, entry "JARVIS
  (voice-pe)", entity `conversation.jarvis_voice_pe`). The pipeline "JARVIS"
  now runs faster-whisper → **JARVIS** → Piper. The token is
  `JARVIS_CONVERSE_TOKEN`, made by `scripts/set-converse-token` (in `.env`
  and the pod's Secret). Checked live: the config flow refuses a wrong
  token; "what time is it" through `conversation/process` (0.3 s) and a
  full pipeline run from text to Piper audio both come back as JARVIS; the
  pod logged `floor: livingroom -> voice-pe`, the laptop and the Voice PE
  sharing one floor.
  The plan asked for a test against `pytest-homeassistant-custom-component`;
  not done: it pins a whole Home Assistant, and watchtower moves the rp4's
  under it anyway. Instead `client.py` holds the wire format with no Home
  Assistant import and is tested against the real hooks listener
  (`tests/test_ha_integration.py`), and the Home Assistant half is checked
  by importing it in the rp4's own container before each restart.
- **Where answers are spoken (owner, 2026-12-17): where the owner is.** The Voice
  PE's home is the **bedroom**; there it answers on its own speaker, which a
  pipeline does anyway. In the **living room** the Nest is the speaker.
  For a Voice PE answer that is moot while it stands in the bedroom; it
  decides part D's announcements (`[home] room_speakers`: bedroom → the
  Voice PE, living room → the Nest). It stood next to the laptop for the
  side-by-side check, and moved to the bedroom on 2026-12-18 (its Home
  Assistant area is Bedroom).
- **Part D, 2026-12-18.** The pod's `room_speakers` names the Voice PE for
  room `voice-pe` (its `/converse` device id):
  - an announcement while the owner last spoke to it is
    `assist_satellite.start_conversation` with the same WAV URL the Nest
    gets: said in the alan voice, then the Voice PE listens without the wake
    word and the answer is an ordinary `/converse` turn ("explain it",
    "silence it"). The motorcycle alarm is `assist_satellite.announce`.
    Home Assistant fetches the URL and streams it to the satellite.
  - the satellite `listening`/`processing`/`responding` counts as a
    conversation (`AttentionSettings.satellites`, every satellite among the
    speakers), and its going back to idle is a break.
  - lines said in its room after the `/converse` answer went back are said
    on it (known issue #24, fixed): `announce`, or `start_conversation` for
    a question. The standby line is not.
  - not done: `ask_question` (a plain yes/no) — `start_conversation` already
    brings the answer back through JARVIS, which does its own yes/no.

## Parts, in build order

### 0. Spike (half a day, once the device has arrived)

- Adopt the Voice PE in HA (ESPHome) and set its wake word to **"Hey
  Jarvis"**. Check false wakes over an evening with the TV on, and how far
  away it still hears.
- Measure the pipeline with what exists: HA's default STT and TTS (or
  Wyoming containers on the rp4), from the end of speech to the first sound.
  **The budget is about 2 s.** The STT hop from the rp4 to the cluster goes
  through Twingate. Measure it, don't assume.
- Check that a custom integration loads on this HA: a container install,
  updated by watchtower, **so no add-ons**. Every Wyoming service runs as its own
  container.

### A. Wyoming services on the CPU server (k8s repo, `Voice/`)

- **wyoming-faster-whisper**, `base.en` on CPU: measured 415 ms on clips where
  `small.en` took 1050 ms with identical transcripts (CLAUDE.md, the M3
  notes). It runs on the new CPU node (a `nodeSelector`), so the GPU stays
  with Ollama, Jellyfin and the brain.
- **wyoming-piper** with **en_GB-alan-medium**: the voice JARVIS already
  speaks in, so the Voice PE, the watch and the Nest sound like one
  assistant.
- They are exposed to the rp4 by NodePort (the rp4 reaches 192.168.0.x over
  Twingate, ALLOW_ALL; the Fedora session checked 30766 on 2026-12-13). Then
  they are added in HA as Wyoming integrations, and the Assist pipeline
  "JARVIS" is set up as STT + JARVIS + TTS and assigned to the Voice PE.

Why not JARVIS's own whisper and voder services: they speak plain HTTP, not
Wyoming. A Wyoming shim in front of them is possible later, if one copy of
each model matters more than the separation.

### B. The brain: a text turn from Home Assistant (`POST /converse`)

On the hooks listener (port 8766, through jarvis-lb), with its own bearer
token **`JARVIS_CONVERSE_TOKEN`** (not the Alertmanager one: two callers, two
secrets, each revoked on its own).

```
POST /converse  {"text": "what's the cluster status", "conversation_id": "…", "device_id": "voice-pe"}
→ 200 {"speech": "All 4 nodes are ready, sir…", "continue_conversation": false}
```

- **One turn of the real orchestrator.** The text goes in through
  `RemoteLink.submit` as if transcribed. Everything JARVIS says for that
  turn is **captured** rather than sent to an edge, and returned once the
  orchestrator asks for the next utterance. So NLU, slots, skills, the
  reasoner, the mishearing guess, learning (M7) and memory all behave exactly
  as from the watch.
- **Follow-ups**: if the turn ends in a question ("Did you mean 'flip a
  coin', sir?", the teach dialog, `_decide`), the reply says
  `continue_conversation: true`. HA (2025.4+) then reopens the mic without the
  wake word, and the answer comes back as the next `/converse` with the same
  `conversation_id`.
- **Memory per device**: `device_id = "voice-pe"` gets its own short-term
  memory (`core/memory.py`), as the watch has.
- **One conversation at a time.** The brain has one turn loop. If the watch
  is mid-conversation, `/converse` waits up to a few seconds and then answers
  "One moment, sir, I'm speaking with you on the watch." No turn is ever
  interleaved.
- **Time limit**: HA gives a conversation agent about 30 s. A turn that is
  still running at 25 s (a background build, a slow reasoner) answers "I'm
  working on it, sir," and the result is announced when it lands (M9's
  announcer).
- **Thread budget**: no new thread. The request waits on an asyncio future
  that the captured `say` completes.

### C. The Home Assistant side: a custom integration `jarvis`

`integrations/homeassistant/custom_components/jarvis/` in this repo, copied
to `~/homeassistant/config/custom_components/` on the rp4 (the Fedora session
does rp4 changes):

- a `ConversationEntity` that POSTs the text to `/converse` and returns the
  speech, passing `continue_conversation` through;
- a config flow: the brain URL (`http://192.168.0.10:30766`) and the token;
- deliberately small: one HTTP call and the minimum of HA API, because
  watchtower updates HA under it. A test runs it against
  `pytest-homeassistant-custom-component` at the version the rp4 runs.

Rejected: pointing HA's built-in Ollama integration at an
Ollama-compatible fake on JARVIS. It works until HA changes what it sends
(tools, model listing), and it would make JARVIS impersonate a model server.

### D. M9's attention loop learns about the Voice PE

- **"In a conversation"**: `assist_satellite.voice_pe` being
  `listening`/`processing`/`responding` counts as `busy`, so held
  announcements wait for it to finish.
- **A good moment**: a Voice PE conversation ending is a break, like the end
  of a watch session.
- **Where to speak**: `[home] speaker` may name the Voice PE
  (`assist_satellite.announce` with the same WAV URL), the Nest, or both.
- **The follow-up M9 left out**: after an urgent alert or a critical story,
  `assist_satellite.start_conversation` says it and then **listens without
  the wake word**, so "explain it", "mute that product" or "silence it for an
  hour" work right there. `ask_question` covers a plain yes/no.

### E. Privacy, stated plainly

- Nothing leaves the Voice PE before "Hey Jarvis". After it, the audio goes
  to HA and to the Wyoming STT in the cluster, **all on the owner's own
  machines**. No Google, and no Nabu Casa unless chosen.
- The hardware mute switch cuts the mics. "Stop listening" is not needed for
  it.
- `/converse` text is logged like any turn (M7's interaction log); audio is
  not kept anywhere.

## Verification

Tests first (fakes for HA and the orchestrator's link):

- `/converse`: refused without its token and with the Alertmanager token; one
  turn returns exactly what JARVIS said in it; a turn ending in a question
  sets `continue_conversation`, and the next call with the same id answers it;
  a call during a watch conversation waits and then gets the busy line; a turn
  past the time limit gets the holding line, and the result is announced
  later.
- The orchestrator sees a `/converse` turn as device `voice-pe` (memory,
  interaction log, learning), and the watch's session is unaffected.
- The integration: a config flow with a bad URL or token fails cleanly, and a
  happy-path call with a fake brain works.
- Attention: the Voice PE being busy holds an announcement; it going idle
  releases it; `announce` and `start_conversation` are called with the right
  entity and URL.
- Threads: `/converse` adds none (`threading.enumerate()` before and after).

Dry-run (CLAUDE.md step 4), on the real device:

- "Hey Jarvis, what time is it" → the clock, in the alan voice, in ≲ 2 s;
- "Hey Jarvis, any alerts" → M9's digest;
- a mishearing → "Did you mean …?" → "yes" with no second wake word;
- "Hey Jarvis" while the watch is mid-conversation → the busy line;
- **one "Hey Jarvis …" with the laptop and the Voice PE side by side → one
  answer, from one of them** (the owner's criterion, 2026-12-17), ten times
  in a row, with the request said at different distances from each;
- a test urgent alert → said on the Voice PE, then "explain it" with no wake
  word;
- the brain's thread count flat across ten conversations.

## Open questions for the owner

1. **Buy the device**: one Voice PE (about €60), from the Home Assistant
   shop or a reseller. Where will it stand, in the same room as the Nest?
2. ~~**Where answers are spoken**~~ Answered 2026-12-17: where the owner is
   (Status): the Voice PE in the bedroom, the Nest in the living room.
3. **Which brain**: `/converse` goes through jarvis-lb like everything else,
   so the dev brain when it runs, else the pod. Fine as it is?
4. **The CPU server**: its node name, for part A's `nodeSelector`. This is
   the first thing that gives it real work.
