# Milestone 9, stage 1: outcome

**Built:** 2026-12-13, on branch `m9-stage1` (from `m9-plan`). Plan:
`PRD/milestone-9-screen-and-security-news.md`. Stage 1 is parts C to F:
presence, the Google Home speaker, the alarm-stack and cybernews. The screen
(parts 0, A, B, G) is stage 2.

**Deployed 2026-12-13** on the owner's go-ahead: cybernews `4c2f1d4`, k8s
`0619035` (applied), alarm-stack `78629e5` (its CI), JARVIS `develop`
(the pod rolled, NLU v39), the dev `config.toml` blocks, and one new
`JARVIS_HOOK_TOKEN` in the dev `.env`, `jarvis-env` and `alertmanager-jarvis`.

**Live checks after deploying:** `GET /api/stories` on the LAN address
returns the stories, and through the public host 404. jarvis-lb's NodePort
30766 answers healthz, and `/alerts` without a token gets 401. Alertmanager's
running config has the second webhook with the token file. A test
announcement from the pod ("Sir, this is a test announcement…") **played on
the Nest Mini**: the owner heard it, and HA's history shows the speaker
playing at volume 0.6 for 5 s.

**Found by that first real announcement and fixed:** Home Assistant answers
`play_announcement` only once the line has played, so the 8 s call timeout
turned a line that did play into a "failure", which would also have sent it to
the watch. The announcement call now waits up to 90 s
(`Announcer.PLAY_TIMEOUT_S`, with a test).

## What JARVIS does now

Under `python -m jarvis serve` with `[attention] enabled`:

- **Alerts from the alarm-stack** arrive as Alertmanager's webhook on a new
  port, 8766 (`POST /alerts`, bearer `JARVIS_HOOK_TOKEN`). JARVIS is a second
  webhook in the existing `ntfy` receiver, so it gets exactly what the phone
  gets: commute mutes, inhibits and repeats apply unchanged, and Watchdog
  never reaches it.
- **Stories from cybernews** are polled every 2 minutes from a new LAN-only
  `GET /api/stories`. cybernews's own severity, inventory hits and ⭐
  important rule decide what matters. JARVIS does not rank them again.
- **The decision table** (`jarvis/attention/policy.py`, code, not the LLM):

  | Level | Comes from | At home |
  |---|---|---|
  | bike | swetrack + critical | said at once, on the speaker and the watch, through a conversation, quiet hours, do-not-disturb and the hourly cap |
  | now | critical/urgent alert; critical story on your servers or ⭐ | said at once unless in a conversation, quiet, DND or past 2 an hour; then held |
  | break | high alert; high story on your servers; critical story elsewhere | held for the next break |
  | digest | warnings, everything else | never spoken: "any alerts?", "any security news?" |

  **Away** (the phone off the home WiFi for 2 minutes) nothing is spoken.
  When the phone is back, after `welcome_delay_s`, one welcome-back line says
  what is **still** firing first, then what came and cleared, then the news.
  A resolved alert is said ("That has cleared, sir: …") only if its firing
  was said. A story opened in cybernews before it was said is dropped.
- **"The next break"** before the screen agent: a conversation with JARVIS
  ends, the TV or the Nest stops playing, the phone's DND turns off, quiet
  hours end, or 30 minutes at the latest.
- **Speaking:** the line is rendered by the voder in JARVIS's own Piper voice
  into `data/attention/audio/<unguessable>.wav`. Music Assistant's
  `play_announcement` on `media_player.living_room_speaker_2` fetches it
  through jarvis-lb's NodePort 30766 (the rp4 reaches 192.168.0.10 through its
  Twingate route; checked by the Fedora session). The music pauses, the line
  plays, the music resumes. If HA or the voder fails, the line goes to the
  watch instead. Urgent and bike lines also go to the watch.
- **Once only, either brain:** `data/attention/state.json` (shared, flock'd)
  holds a lease. The dev brain (priority 1) takes it from the pod (0), and a
  holder that stops renewing loses it in 30 s. Either brain's hook writes
  alerts to the shared inbox, and only the holder decides and speaks.
  Announced keys survive restarts. The first start marks the existing news as
  seen, rather than reading two days of it aloud.
- **Skills:** `alert_status` ("any alerts?", "is anything wrong?"),
  `security_news` ("any security news?", "what affects my servers?"),
  `quiet_time` ("not now", "be quiet for half an hour", "you can talk again").
  They reach the loop as `ctx.attention`. `python -m jarvis text` gets
  `ctx.attention` too: the skills work there against the shared state, without
  the loop or the hooks.

## Where it differs from the plan

- **Presence is polled, not pushed.** JARVIS reads
  `sensor.samsung_galaxy_fold_7_wi_fi_connection` (and the DND sensor and the
  media players) every 10 s over the Twingate resource. So there is no `POST
  /presence`, and Home Assistant needs no automation and no `rest_command`.
- **The hooks have their own port (8766).** The brain's 8765 speaks only the
  WebSocket handshake, and `websockets` refuses a POST.
- **Not in stage 1:** the `home` control skill ("turn off the bedroom
  light"), and "explain it" / "mute that" as follow-ups to an announcement on
  the Nest (it has no mic; ask on the watch).
- **`[home]` defaults name this house's entities** (the Fold 7's sensors, the
  `Navanda` SSID prefix), as `config.example.toml` documents.

## Verification

**Tests** (written first): `tests/test_attention.py` (75: the decision table
row by row, levels, webhook and story parsing, wording, presence and its
grace, the lease, the loop's scenarios, the announcer, the hooks, no thread
left behind, the HA token never logged, the sandbox gets neither secret),
`tests/test_attention_skills.py`, `tests/test_attention_config.py`, and three
in `tests/test_orchestrator.py` (the session listener).

One test was corrected while making it pass, and it is said here: the
away-and-back scenario advanced the clock 200 s **and** turned the WiFi off
in the same tick. Presence counts the grace from when it *sees* the phone
gone, which is the conservative reading, so the test now ticks once at the
drop. `tests/test_config_example.py` allows `[attention] lease_priority`
undocumented: it is derived from where the brain runs, not a setting.

Three new builtins first failed `test_every_builtin_passes_the_validator`
(`permissions=frozenset()` is not a literal). They now declare `fs_read` /
`fs_write`, which is what they do.

**Full suite:** 1349 passed, 2 skipped (1348 before the timeout fix) (the baseline before stage 1 was 1250 passed, 2 skipped).

**Dry run** (`python -m jarvis -v serve` from the worktree, on 18765/18766,
whisper off, its own copy of `data/`, `speaker = ""`, so nothing played in
the house; a local copy of the cybernews branch's HTTP handler with a seeded
test database on 18886):

- real Home Assistant presence: home, so lines were "said" (queued for the
  watch, which was not connected to this brain);
- an urgent alert said once; the wrong token got 401; healthz ok;
- a critical k3s story hitting `master` said at once; a medium story only in
  the digest; the pre-existing story not read out;
- a high alert and the urgent one's "cleared" line held, then said together
  after `max_hold_min` (2 in the dry-run config);
- a repeat of an announced alert skipped;
- a Piper WAV rendered by the real voder and fetched through
  `http://192.168.0.10:18766/announce/…`: 6.4 s, 22050 Hz;
- `python -m jarvis text` scripts: "any alerts" / "is anything wrong" / "status
  report" → `alert_status` with the live state; "any security news" / "what
  affects my servers" → `security_news`; "not now jarvis" (first classified as
  a greeting, so more examples were added), "be quiet for half an hour" →
  30 min, "you can talk again" → resume; greetings and the clock unchanged.
- Ctrl-C: the voder stopped, the ports were freed, the lease was released, no
  traceback.

**Threads** (live process, `/proc/<pid>/task`): 65 at ready; 66 to 67 after
the first announcements; 80 → 83 under 30 concurrent hook requests per round,
and flat at 83 in the third round. That is asyncio's default executor filling
to its cap (20 workers on 16 cores), not a leak. Unit tests: the hooks and
the loop leave no thread behind.

**Not tested live:** the welcome back with the real phone leaving and
returning, and a real alarm-stack alert (it comes with the next one that fires).

## Deploying (for the owner)

| Repo | Branch | What |
|---|---|---|
| JARVIS | `m9-stage1` | the code; merge into `develop`, and the builder rolls the pod |
| cybernews (Forgejo) | `jarvis-api` | `GET /api/stories`; push `main`, then `~/git/k8s/CyberNews/build.sh` |
| alarm-stack (Forgejo) | `jarvis-webhook` | the second webhook; push `main`, and CI deploys it |
| k8s (GitHub) | `jarvis-attention` | jarvis-lb frontend + NodePort 30766, the brain's port 8766, NetworkPolicy, the pod's `[attention]`/`[home]` (rebuilt from the **live** ConfigMap: git had drifted on timezone and the reasoner) |

Secrets: one new random `JARVIS_HOOK_TOKEN` goes in three places: the dev
`.env`, the pod's `jarvis-env` Secret (with `HA_TOKEN`), and the alarm-stack
Secret `alertmanager-jarvis` (key `token`). The dev `config.toml` gets the
same `[attention]` and `[home]` blocks as the pod's.

Order: cybernews, then k8s (lb, service, netpol, ConfigMap), then the secrets,
then JARVIS (develop), then the dev config, then alarm-stack last (until
JARVIS listens, Alertmanager's JARVIS webhook only fails and retries; the ntfy
push is independent).
