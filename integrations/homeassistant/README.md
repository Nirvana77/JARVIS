# JARVIS as a Home Assistant conversation agent

M10 part C (`PRD/milestone-10-hey-jarvis-voice-pe.md`). Home Assistant keeps
the wake word, the microphone and the speech; this integration hands the
text to the JARVIS brain's `POST /converse` and gives its answer back.

## Install (the rp4)

Home Assistant runs there as the `homeassistant` container, config in
`/config`. From a machine that can SSH to it:

```bash
cd integrations/homeassistant/custom_components
tar czf - --exclude=__pycache__ jarvis | ssh <rp4> \
  'docker exec -i homeassistant sh -c "mkdir -p /config/custom_components && tar xzf - -C /config/custom_components"'
# before restarting, check it imports under that Home Assistant:
ssh <rp4> 'docker exec homeassistant sh -c "cd /config && python3 -c \"import custom_components.jarvis.conversation\""'
```

then restart Home Assistant (Developer tools → Restart; not during an
automation you care about).

## Set up

1. `scripts/set-converse-token` on the brain machine: a new
   `JARVIS_CONVERSE_TOKEN` in `.env` and the pod's Secret, pod restarted.
2. Settings → Devices & services → Add integration → **JARVIS**: URL
   `http://192.168.0.10:30766` (jarvis-lb's hooks port, so the dev brain when
   it runs, else the pod), the token from `.env`, device id `voice-pe`.
3. Settings → Voice assistants → the pipeline **JARVIS** → Conversation
   agent: **JARVIS (voice-pe)**.

A new token (run the script again) means reconfiguring step 2.

## What it does

One `POST /converse` per sentence, `{"text", "device_id", "conversation_id"}`,
with a 28 s limit (the brain answers within 25). `continue_conversation` is
passed through, so a JARVIS question keeps the Voice PE listening. An empty
answer is silence on purpose: the same request was heard first by another
device in the room, which answers it. If the brain cannot be reached the
Voice PE says "I can't reach JARVIS right now."

`client.py` imports nothing from Home Assistant, so JARVIS's own suite tests
it against the real hooks listener (`tests/test_ha_integration.py`).
