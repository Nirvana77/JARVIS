"""Constants for the JARVIS conversation agent."""

DOMAIN = "jarvis"
CONF_URL = "url"
CONF_TOKEN = "token"
CONF_DEVICE_ID = "device_id"
DEFAULT_URL = "http://192.168.0.10:30766"
#: what JARVIS keeps this agent's memory and interaction log under
DEFAULT_DEVICE_ID = "voice-pe"
#: JARVIS answers within 25 s; Home Assistant gives an agent about 30
TIMEOUT_S = 28
