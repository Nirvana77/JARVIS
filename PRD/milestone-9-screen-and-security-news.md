# Milestone 9: JARVIS watches the screen and the security news

**Asked for:** 2026-12-13, by the owner: *"I set up a server with a lot of CPU
power on the k3s. Can we use it, with JARVIS at the helm, to create an
interactive way for JARVIS to see what I'm doing and react?"* Then: *"Screen
first, react to cybernews that is important and that can affect the day to day
and my k3s + AI PC security. Let's start there, but I would like to have
JARVIS connected to my cameras. That can wait."* And during planning: *"Could
we connect him to my Google Home? And only speak when the WiFi in my Home
Assistant sees my phone? I would like to connect him to both if possible."* And: *"Also can we connect
him to the alarm-stack and have that announced when I'm home if something
happens?"*

| Question | Answer |
|---|---|
| See what? | **The screen first.** Cameras come in a later milestone (see the end of this plan). |
| React to what? | **Security news that affects the owner's own machines**: the k3s cluster (nodes, apps, the ESXi host) and the AI PC (`kevin-ai`), plus news big enough to matter day to day. |
| Where does he speak? | **Through Google Home too**: the Living Room Nest Mini, by way of Home Assistant. |
| When may he speak? | **Only when the phone is on the home WiFi**, as Home Assistant sees it. |
| The alarm-stack? | **Announced when he is home**, by the same presence gate. |
| Who judges the news? | **cybernews does**, and it already does this. JARVIS does not read RSS or rank stories again. |

## Where things stand today (2026-12-13)

- **JARVIS mostly answers you.** A turn starts with something heard. The only
  way it speaks first today is a timer firing or `python -m jarvis notify`,
  which goes through the brain's HTTP notify path
  (`remote/server.py: _http_notify`) to the watch.
- **cybernews already sorts the news** (`~/git/cybernews`, namespace
  `cybernews`, 2 pods, one leader). Its pipeline is RSS, then Ollama, then a
  severity (low/medium/high/critical), dedup, mutes, "⭐ important" products,
  then an ntfy push. Its **inventory** (`CyberNews/prod/60-inventory.yaml` in
  the k8s repo) lists the software on `kevin-ai`, the three k3s nodes, the k3s
  apps, the rp4, the ntfy droplet and the ESXi host. A story that names that
  software gets "🖥️ your servers" and goes one priority step up. It can also
  explain a CVE in plain words (`/explain`).
- **cybernews has no machine-readable API.** It has pages only (`/`, `/a/<id>`,
  `/dashboard`), plus the ntfy topic, which needs a login to read.
- **Nothing knows what the owner is doing.** JARVIS cannot tell a focused hour
  of coding from an idle screen, so it cannot pick a good moment to speak.
- **Two brains.** The dev brain and the pod share `data/`, and HAProxy sends
  the watch to the dev brain whenever it runs. If both of them polled the news,
  every story would be announced twice.

## The loop this milestone builds

```
desktop agent (the PC) ──► observer (k3s, the CPU server) ──► activity state
   window title, app,         OCR on a changed frame              "focused: VS Code, 40 min"
   idle time, frame on change                                     "idle 6 min" / "in a call"
                                                                        │
cybernews ── GET /api/stories?since= (LAN) ──► JARVIS attention loop ◄──┘
   severity, your-servers hits,                  decides: now / at the next break /
   CVEs, product, ⭐ important                    in the morning digest / never
                                                        │
                                                        ▼
                                speak (speaker or edge) + watch notify
                                "Sir, a critical k3s CVE affects all three nodes.
                                 Shall I explain it?" ─► cybernews /explain
```

The hard part is not seeing. It is **knowing when to keep quiet.** Every rule
below leans towards silence.

## Parts, in build order

### 0. Spike: what the desktop allows (half a day, before anything else)

Under Wayland a program cannot read another window's title or take a
screenshot without help:

- **GNOME on Wayland** (Fedora's default): reading the active window title
  needs a Shell extension (for example *Window Calls*, over D-Bus).
  Screenshots go through `xdg-desktop-portal`, which asks for permission once
  (or every time, depending on the version). Idle time comes from
  `org.gnome.Mutter.IdleMonitor`.
- **X11**: `xdotool`/`xprop` and `mss` just work.

Find out which PC the owner sits at, which session type it runs
(`echo $XDG_SESSION_TYPE`) and which of these works there. Write the result in
the outcome. **The answer sets part A's design**, so nothing is built before
it.

### A. The desktop agent (`jarvis/observe/agent.py`, runs on the PC)

A small process with a systemd user unit and a light import graph, like the
edge's (a test enforces that, the same way as `test_edge_imports.py`). Every
`interval_s` (default 5) it collects:

- the active app and window title, and the idle seconds;
- whether something fullscreen is running (game, video, presentation) or a
  call (the app list in `[observe] call_apps`: Teams, Zoom, Discord, Meet in a
  browser title);
- **only when the screen changed** (a perceptual hash differs past a threshold)
  **and OCR is on**: a downscaled grayscale frame.

It sends this to the observer over an authenticated WebSocket, with a device
token in `.env` the same way an edge does. **It never sends anything while
`[observe] paused` is set or the screen is locked.** Privacy rules:

- `[observe] exclude_apps` (default: password managers, banking in a browser
  title, `keepassxc`, `1password`, `bitwarden`): neither the title nor a
  frame of these is ever sent.
- Frames are never written to disk on either side and never logged. Only the
  derived text state is kept, and only in RAM, for `history_min` (default 30).
- Saying "stop watching the screen" or "pause observing" stops it at once,
  and the agent's tray icon shows that it is off.

### B. The observer service (`services/observer/serve.py`, on the CPU server)

A service on the new CPU node (`nodeSelector`), in its own namespace and with
its own manifests in the k8s repo (`Observer/`), deliberately not importing
`jarvis`, like `services/whisper`:

- OCR with Tesseract, run only on changed frames, which is well under a second
  on a strong CPU. The text is reduced to *signals*, not kept whole: an error
  or traceback seen, a test run failing ("FAILED", "N failed"), a CVE id, a
  cybernews story URL, a `kubectl`/`ssh` session to a node.
- An **activity state**, a small JSON with `app`, `title`, `focus_min`,
  `idle_s`, `fullscreen`, `in_call` and `signals[]`, served on
  `GET /state` and pushed to JARVIS on change.
- **No vision model in this milestone.** The title plus OCR answers "what is he
  doing" well enough for the reactions below. A small vision model on the CPU
  takes about 5 to 30 s a frame. It comes with the cameras, where there is no
  title to read.

### C. cybernews: a machine-readable feed (change in the cybernews repo)

`GET /api/stories?since=<ts>` is served **only on the LAN address**
(`REQ.private`, like server names today) and returns JSON for stories in
status `relevant`: id, headline, summary, severity, escalated, product,
app_type, CVEs, the `server_hits` per server, important and muted flags,
read_at and the story URL. It is a GET with no side effects (unlike `/a/<id>`,
it must not mark anything read). It needs a network policy in the k8s repo
that admits the `jarvis-brain` pod and the dev brain's host.

This is chosen over subscribing to the ntfy topic because it gives
**structured fields** (which servers are hit, which CVEs) and needs no new ntfy
user, whose creation needs sudo on the droplet.

The owner opening a story in cybernews (`read_at` set) means "already seen":
JARVIS does not bring it up again.

### D. The attention loop (`jarvis/attention/`, in the brain)

One asyncio task, started like `Knowledge.watch`. It polls cybernews every
`[attention] news_interval_s` (120) and takes in observer states.

**Only one brain runs it at a time.** It takes a lease file under
`data/attention/` (an atomic write with an expiry, the way M7's locked writes
work), and announced story ids go to `data/attention/announced.jsonl`, so the
two brains never repeat each other, and a restart does not either.

The decision table. **It is code, not the LLM**, so it can be tested and
explained:

| Story | Owner state | What JARVIS does |
|---|---|---|
| critical **and** hits a server (or ⭐ important) | anything except in a call | **Speaks now**, one line, and pushes it to the watch. |
| critical and hits a server | in a call / fullscreen | Watch notify now, speaks when the call ends. |
| high and hits a server | focused | Holds it until the **next break** (below). |
| high and hits a server | idle / at a break | Speaks. |
| critical, no server hit ("day to day": a browser 0-day, a big breach) | any | Next break, one line. |
| anything else | — | Never spoken. It goes in the **digest** ("any security news?" and the morning brief). |
| muted, or already read in cybernews | — | Never. |

**What "the next break" is.** A held item is said at the first of these:

| Signal | Source | Available |
|---|---|---|
| The PC has had no keyboard or mouse input for `break_idle_s` (60) | desktop agent | screen stage |
| An app switch after `focus_min` (25) in one app | desktop agent | screen stage |
| The screen is unlocked, or a call or fullscreen app ends | desktop agent | screen stage |
| A conversation with JARVIS just ended (the follow-up window closed) | the brain itself | stage 1 |
| Media stopped: the TV or the Nest Mini went from playing to idle or paused | Home Assistant | stage 1 |
| The phone's do-not-disturb turned off | HA, `sensor.samsung_galaxy_fold_7_do_not_disturb_sensor` | stage 1 |
| **The longest wait**: `max_hold_min` (30) has passed | a timer | always |

**Before the screen agent exists** (stage 1), JARVIS cannot see focus, so
it treats the owner as focused. It uses the stage-1 signals, and the timer
guarantees that nothing waits longer than `max_hold_min`. The screen agent
only makes the moment better chosen. While the phone's do-not-disturb is
on, only the motorcycle alarm is spoken, and the rest waits.

Bounds: at most `max_interrupts_per_hour` (2) spoken interruptions, and nothing
spoken during `[attention] quiet_hours` (it reuses the shape of cybernews's
quiet hours: held, then said "overnight" at the first break). "Not now",
"quiet for an hour" and "do not disturb" are new meta intents in `intents.json`.

**The wording.** A template line in the persona's voice ("Sir, a critical
flaw in k3s affects master, worker-1 and worker-2."), filled from cybernews's
fields. The local reasoner only shortens a summary, and voice.py's
lost-content check still applies. **Claude is not called.** An answer comes from
cybernews, a skill and the local reasoner, as everywhere else.

**The follow-up.** The announcement opens the follow-up window. "Explain it"
asks cybernews for its CVE explanation (`/explain`, already built), "open it"
sends the story link to the watch or the PC, and "mute that product" is
cybernews's signed mute.

### E. Home Assistant: presence and the Google Home speaker

Home Assistant runs on the rp4 (`192.168.1.169:8123`, Docker). It already
knows the phone's WiFi SSID (the Companion app's Wi-Fi connection sensor). It
also drives the Nest Mini "Living Room speaker"
(`media_player.living_room_speaker_2`, through Music Assistant).

**The network comes first.** On 2026-12-13 `kevin-ai` (192.168.0.10) **could
not reach** `192.168.1.169:8123` (timeout). The two LANs are joined by
**Twingate**, not by routing: the rp4 is the Twingate connector for 192.168.1.x
and runs a headless client (service account `rp4-gateway`) that routes
192.168.0.0/24 into its `sdwan0`. kevin-ai runs the headless client too
(service key `/etc/twingate/service_key.json`). On 2026-12-13 its only resource
was `PC` = 192.168.1.115, which is why HA timed out.

- **Speaking and controlling: a Twingate resource.** Add "Home Assistant" =
  `192.168.1.169`, **TCP 8123 only**, granted to **kevin-ai's service
  account**. Never grant it to `rp4-gateway`: that account must not get a
  192.168.1.x resource, or the rp4 routes its own LAN replies into the tunnel.
  The brain then calls `http://192.168.1.169:8123` directly (`[home] url`).
  This is encrypted end to end, limited to one port, and revoked in one place.
- **Rejected: a port forward on the Archer** (first chosen, then dropped on
  2026-12-13 on the owner's request, explained by the Fedora PC session). HA's
  replies to 192.168.0.x would go into the rp4's Twingate route instead of back
  through the Archer's NAT (the Archer also has a static route
  192.168.0.0/24 → 192.168.1.169), so the connection would break. And it would
  expose HA, with an admin-equivalent token in plain HTTP, to every device on
  192.168.0.x, around the rp4's UFW and Twingate's access control. If the
  owner already created the forward, remove it.
- **Check the pod path.** The dev brain on the host uses `sdwan0` directly.
  The `jarvis-brain` pod's traffic must leave the node the same way (k3s/flannel
  SNATs traffic leaving the cluster CIDR, so it should follow the host's
  route). Verify it with a **real request** from both, `curl -H "Authorization:
  Bearer …" http://192.168.1.169:8123/api/` → `{"message":"API running."}`,
  not a port probe: the Twingate client accepts TCP on any port locally.
  **Verified 2026-12-13**: from the kevin-ai host and from the `jarvis-brain`
  pod, `/api/` with no token answers **401**, so HA is reachable on both paths
  and only the token is missing. It first hung, because the rp4's connector
  (`twingate-rp4`) is a Docker container on the bridge (172.17.0.3), so UFW saw
  it arrive on `docker0` and dropped it. The fix, on the rp4:
  `ufw allow in on docker0 from 172.17.0.0/16 to any port 8123 proto tcp`.
- **Presence: HA pushes it to JARVIS.** An HA automation on the phone's WiFi
  sensor sends a `rest_command` to a new brain endpoint, `POST /presence`, with
  a token, beside `_http_notify`. That is an event and not a poll, so it is
  instant. HA→brain follows the rp4's own Twingate route to 192.168.0.x, which
  already works (the laptop reaches 192.168.0.100). At startup JARVIS also reads
  the state once over the resource above, and assumes "away" until it knows.

**The presence gate** (`[home] presence = "wifi"`):

- "Home" means the phone's SSID starts with `[home] ssid_prefix` (`Navanda`),
  which is what the owner asked for. GPS is not used, because
  `binary_sensor.kevin_home` (GPS **or** WiFi) is too loose to decide when to
  speak. A phone in deep sleep sometimes drops WiFi, so "away" counts only
  after `away_grace_s` (120, the same 2 minutes `kevin_home` already uses).
- **Away**: nothing is spoken anywhere. A critical story that hits a server
  still goes to the **watch and ntfy** (cybernews pushes it anyway), and
  JARVIS keeps it for a **"welcome back" line** when the phone returns. The
  Welcome home automation's playlist then ducks for it.
- **Home**: the part D table applies.

**Speaking through Google Home.** JARVIS keeps **its own voice**. It renders
the line with Piper (the voder service) into a short-lived WAV under a signed
URL on the brain, then asks HA to play it on the Nest Mini with Music
Assistant's `play_announcement`. That pauses the music, plays the line and
resumes. Plain `media_player.play_media` would stop the playlist. Where it speaks
is `[home] speak_on` (`watch`, `nest`, `pc`), with a per-severity choice, for
example critical on all, high on the Nest and the PC only. Sleep time (00:10
Sun to Thu in HA) counts as quiet hours.

**Controlling the house.** The same HA link gives a `home` builtin skill:
"turn off the bedroom light", "start the vacuum", "is anyone home". It works through
HA's REST API (`/api/services/...`, `/api/states/...`) with a **long-lived
access token in `.env`** (`HA_TOKEN`, never in `config.toml`). It may call only
the entities listed in `[home] allowed_entities`.

**What is not possible: talking to JARVIS *through* Google Home.** "Hey Google,
ask JARVIS …" needed Conversational Actions, which Google shut down in June
2023. HA's Google Assistant integration exposes devices, not a conversation.
Google Home is an **output** for JARVIS. You talk to him through the watch, the
PC's mic or an edge, as now.

### F. The alarm-stack: alerts announced at home

The alarm-stack (`~/git/alarm-stack`, namespace `alarm-stack`, Forgejo
`kevin/alarm-stack`) is Prometheus plus Alertmanager. Its alerts are the motorcycle
tracker (SweTrack: power cut, unexpected motion, geofence, battery), the
homelab (nodes, disks, the NAS, Ollama, Jellyfin, Forgejo, the tunnel), the
media services, the OTA gateway and kevin-ai being busy. Everything goes to one
receiver, `ntfy` (a webhook to the shim, which pushes to the phone).
Alertmanager already applies the commute mute, the repeat intervals and the
inhibit rules.

**JARVIS hears exactly what the phone hears.** It gets a second
`webhook_configs` entry **in the existing `ntfy` receiver**, not a new route,
so every mute, inhibit and repeat applies to JARVIS unchanged, and
`Watchdog` (its own receiver) never reaches him. This is a change in the
alarm-stack repo, which deploys on push through its CI.

- The target is a new brain endpoint, `POST /alerts`, in Alertmanager's webhook
  format. It is authenticated with a bearer token from a `credentials_file`,
  the same way the healthchecks URL is kept out of git.
- **Both brains** get it (two `webhook_configs`): the pod by its Service, the
  dev brain at `192.168.0.10`. Whichever holds the attention lease (part D)
  speaks, and the alert's `fingerprint` plus `startsAt` in
  `data/attention/announced.jsonl` makes it once only. Alertmanager's
  repeats (every 15 min for critical) are therefore not repeated aloud.
- `send_resolved: true`: "The NAS volume is healthy again, sir." This is said
  only for an alert JARVIS announced, and only at a break.
- `alarm-stack`'s NetworkPolicy restricts ingress only, so Alertmanager can
  already call out. The `jarvis-brain` pod's own ingress may need to admit
  it.

**What gets said, by severity** (the alarm-stack's labels, used as they are):

| Severity | At home | Examples |
|---|---|---|
| `critical`, motorcycle (`source="swetrack"`) | **Immediately**, on the Nest Mini and the watch, **even in a call or fullscreen**, outside the per-hour cap. A possible theft is the one thing worth interrupting anything for. The owner confirmed this on 2026-12-13, including when he is working on the bike himself. | MotorcyclePowerCut, UnexpectedMotion, GeofenceBreach |
| `critical` / `urgent`, other | Now, except in a call (then the watch, then spoken after the call). | NodeNotReady, OllamaDown, NASVolumeDegraded, ScrapeTargetDown |
| `high` | At the next break. | MediaServiceDown, ForgejoDown, NodeDiskSpaceHigh |
| `warning` | Never spoken. It goes in the digest: "anything wrong?", "status report". | Ota*, MotorcycleLowBattery |

**Away from home** nothing is spoken: the phone already has the ntfy push.
JARVIS keeps a list, and the welcome-back line summarises it, **saying first what
is still firing** ("While you were out, worker-2 went down for twelve minutes and
recovered. The NAS volume is still degraded.").

**Asking.** A `status_report` builtin ("anything wrong?", "any alerts?")
reads Alertmanager's `GET /api/v2/alerts` (ClusterIP, which needs the
`jarvis-brain` pod added to `alarm-stack`'s default-deny NetworkPolicy, as its
CLAUDE.md requires for every new client) and joins in the
`cluster_status` builtin's view. "Silence that for an hour" creates an
Alertmanager silence, so the phone stops too. It is confirmed by voice first,
because it mutes the phone as well.

The wording is a template per alert in the persona's voice, filled from the
labels and annotations (`summary`, `node`, `device_id`). An alert with no
template uses its `summary` annotation, and the local reasoner only shortens it.

### G. Reacting to the screen

A few reactions in this milestone, each with its own `[attention]` switch and
cooldown, because more of them is how this gets switched off:

1. **The owner is reading a story or CVE that hits his servers** (a cybernews
   URL or a CVE id in the title or the OCR): one line about which machines it
   touches, if he has not heard it from JARVIS already. "That one is on
   worker-1's k3s, sir."
2. **A held story or alert at a break.** This is part D's "next break", driven by the
   observer's state.
3. **A test run keeps failing** (the same failing signal three times in 10
   minutes): "Shall I note it, sir?". The reasoner may offer a hint drawn from the
   OCR'd traceback. It is off by default, the one reaction not about security, and
   it is here to prove the pipeline generalises.

New skills: `security_news` ("any security news?", "what affects my servers?",
the digest), `observe_control` (pause/resume/status) and `what_am_i_doing`,
which reads back the state, so the owner can check what it sees.

## Verification

Tests first (CLAUDE.md order), with fakes for the agent, the observer and
cybernews:

- **The decision table**, row by row, including the per-hour cap, quiet hours,
  the call/fullscreen hold and the release at the next break.
- **Exactly once**: two attention loops on one `data/` dir, only one holds the
  lease, a story is announced once, and a restart after announcing does not
  repeat it. Lease expiry hands over.
- **Read in cybernews means never spoken**; muted means never.
- **Privacy**: an excluded app sends neither title nor frame; paused or locked
  sends nothing; no frame reaches the disk or the log (assert on the tmp dir
  and caplog); the agent's import graph stays light.
- **Presence**: away means nothing spoken anywhere and the story kept; back
  home gives one welcome-back line; a WiFi drop shorter than `away_grace_s`
  changes nothing; `/presence` refuses a bad token.
- **Google Home**: an announcement becomes one `play_announcement` call with a
  signed WAV URL that expires; HA unreachable falls back to the watch; the
  `home` skill refuses an entity not in `allowed_entities`; `HA_TOKEN` never
  appears in a log or in the sandbox env.
- **Alarm-stack**: a fixture of real Alertmanager webhook bodies (firing,
  repeat, resolved, grouped) goes through the table above. A repeat is not
  re-spoken. Resolved is said only for an announced alert. A motorcycle
  critical breaks through a call and the hourly cap. Away gives the
  welcome-back summary with "still firing" first. A wrong token gets 401.
  `amtool check-config` passes on the changed `alertmanager.yml` (the
  alarm-stack's own CI runs it).
- **Wording**: every announcement names the hit servers and the severity, and
  passes `voice.py`'s content check.
- **Threads**: the attention task, the agent's sender and the observer's
  workers leave no thread behind (`threading.enumerate()` before and after).
- cybernews side (its own repo): `/api/stories` is refused on the public host,
  has no side effects (`read_at` is unchanged), and returns `server_hits`.

Dry-run: run the real agent on the owner's desktop against a test observer, and
a fake cybernews feed with one critical story that hits a server:

- typing in VS Code: held; going idle: spoken within one interval;
- in a call: watch only; after the call: spoken;
- a test alert posted to Alertmanager (`amtool alert add`, label
  `source=jarvis-test`): spoken at home, once, then "resolved" after it
  expires; a fake MotorcyclePowerCut interrupts a call;
- phone's WiFi off: silent; back on: the welcome-back line on the Nest Mini,
  and the music resumes after it;
- "explain it" gives cybernews's explanation; "not now" defers it;
- thread counts on the brain stay flat across announcements.

## Open questions for the owner

1. **Which PC is watched**, kevin-ai or the Fedora desktop, and is it GNOME on
   Wayland? (Part 0 checks this, but the answer decides how much the setup asks
   of him.)
2. ~~How the brain reaches Home Assistant~~: **Twingate** (decided
   2026-12-13, replacing the port forward). Still needed: the resource in the
   Twingate admin (part E) and an HA long-lived token for JARVIS in `.env`
   (`HA_TOKEN`).
3. **The CPU server**: its node name, and does it join k3s as a worker (so the
   observer gets a `nodeSelector`) or run plain services?
4. Should the inventory grow **versions** (k3s 1.x.y, kernel, NVIDIA driver)?
   Then "affects your servers" can become "affects your version". That is a
   cybernews change, and a natural follow-up.

## Things to ask when starting this project

Collected on 2026-12-13, when the owner asked for them to be gathered here:
every question still open across M9 (the screen, the cameras), M10 (the
Voice PE) and M11 (JARVIS in every room). Ask these before the work they
belong to starts. What is already known is stated with each question, so
nobody asks it twice.

### The cameras (the next vision milestone)

What exists: the living-room laptop has a webcam (USB2.0 HD UVC WebCam,
`/dev/video0`), and the edge service's user is in the `video` group (since
2026-12-13). JARVIS does not use it yet: the edge handles sound only.

1. ~~What should JARVIS do with a camera?~~ **Answered 2026-12-13:** *"Help
   JARVIS understand. It has the ears, mouth and a brain; the camera is the
   eyes."* So the camera is not a single feature (watch the bike, count
   people). It is **a sense**, like the mic: what JARVIS sees becomes part of
   what he knows about the room, and he uses it the way he uses what he
   hears. What that means for the design:
   - **Seeing feeds understanding, not a separate skill.** A turn can use what
     is in view ("what am I holding?", "is that the right cable?"), and the
     attention loop can use who is there and what they are doing (busy at the
     bench, someone else in the room, nobody home) the way M9 uses presence.
   - **Eyes like the ears:** on the edge that has them (the laptop's webcam
     first), with the same rule as the wake word: what the camera sees stays on
     the machine until there is a reason to look, and is processed on the k3s
     workhorse, never in the cloud (question 4).
   - **Two speeds**, the plan in "Later: cameras" below: a cheap, constant
     "is someone there, roughly doing what" (person detection, a few frames a
     second), and a vision model only when asked or on an event.
   Questions 2 to 6 now decide the details.
2. **Which cameras?** The laptop's webcam only, or also the home cameras
   (which ones, and can they give an RTSP stream, directly or through Home
   Assistant)?
3. **When does he look?** All the time (person detection only, a few frames a
   second), only on an event (a door, the bike alarm, presence), or only when
   asked ("Jarvis, look at this")?
4. **Where are images processed, and kept?** The plan is the k3s CPU
   workhorse, never a cloud service, and no frames kept. Confirm, or say how
   long an event clip may be kept.
5. **Privacy:** guests in the room; rooms and times he never looks; a spoken
   "stop looking"; does the webcam's light have to be on whenever he looks?
6. **The bike:** should a camera confirm the motorcycle alarm (a picture to
   the watch, "someone is at the bike") before or with the announcement?

### The screen (M9 stage 2, the desktop agent)

7. **Which PC is watched?** The plan named kevin-ai or the Fedora desktop. The
   Fedora PC is going offline (2026-12-13), so: kevin-ai, the laptop, or
   both? On GNOME/Wayland, part 0's spike decides how much setup it needs.
8. **The CPU server:** its node name, and does it join k3s as a worker (so the
   observer and the speech pods get a `nodeSelector`) or run plain services?
   Until it exists, the work runs on kevin-ai's node, never on k3s-master.
9. Should the cybernews inventory grow **versions** (k3s, kernel, NVIDIA
   driver), so "affects your servers" can become "affects your version"?

### The living-room laptop and the other rooms (M11)

10. ~~Does "Hey Jarvis" work from the sofa?~~ **Yes (2026-12-13):** the
    owner said it from the sofa and from the far end of the room, and it
    worked, at the corrected mic level (Internal Mic Boost 0 dB, Capture 70%,
    saved; before, +30/+30 dB saturated even a silent room). Still open: how
    many false wakes over an evening of TV? Change `wake_threshold` (0.5) only
    on that evidence.
11. **In the living room, who speaks when JARVIS speaks first:** the Nest
    (better sound, pauses the music; today's default) or the laptop? Answers to
    "Hey Jarvis" always come from the laptop.
12. **The office:** the Fedora PC was the planned second room and is going
    offline. Is there an office edge at all, on which machine, with which
    mic (a headset only hears its wearer)?
13. When a PC is in use, should alerts wait until you stop ("busy"), or should
    it only mean "the owner is in that room"? The default is the second,
    or nothing would be said during working hours.
14. Part A, speech on the k3s workhorse (whisper and voder as pods): start it
    now on kevin-ai's node, or wait for the CPU server?

### The Voice PE (M10, plan on branch `m10-plan`, not merged)

15. **Buy one?** About €60. If the laptop covers the living room, is a Voice PE
    still wanted, and for which room?
16. Answers on the Voice PE's own speaker and announcements on both (the
    recommendation), or something else?

## Later: cameras (a separate milestone, not this one)

What this milestone leaves ready for it: the observer service is where camera
streams (RTSP) would land, the activity state gains `presence`/`room`, and the
attention loop already knows how to hold and release. That is where the CPU
server's power actually goes: person detection on every camera (a small YOLO
or OpenVINO on CPU, a few frames a second) and a vision model only on events.
Home Assistant already tracks presence, which is a cheaper first signal.
