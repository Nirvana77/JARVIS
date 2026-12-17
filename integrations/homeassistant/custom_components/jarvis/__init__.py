"""JARVIS as a Home Assistant conversation agent (JARVIS M10, part C).

Home Assistant keeps the wake word, the microphone and the speech; JARVIS
gets the text of what was said and answers it. One HTTP call per turn, to
the brain's POST /converse, and the least Home Assistant API that does it,
because watchtower updates Home Assistant underneath it.
"""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant

PLATFORMS = (Platform.CONVERSATION,)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
