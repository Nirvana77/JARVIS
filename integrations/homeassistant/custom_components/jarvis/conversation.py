"""The conversation entity: Home Assistant's text in, JARVIS's answer out."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

import aiohttp

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.chat_session import async_get_chat_session
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import client
from .const import CONF_DEVICE_ID, CONF_TOKEN, CONF_URL, DOMAIN, TIMEOUT_S

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry,
                            async_add_entities: AddConfigEntryEntitiesCallback) -> None:
    async_add_entities([JarvisAgent(entry)])


class JarvisAgent(conversation.ConversationEntity, conversation.AbstractConversationAgent):
    """Every sentence goes to JARVIS; JARVIS decides what it means."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supports_streaming = False

    def __init__(self, entry: ConfigEntry) -> None:
        self.entry = entry
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = {
            "identifiers": {(DOMAIN, entry.entry_id)},
            "name": entry.title,
            "manufacturer": "JARVIS",
            "entry_type": "service",
        }

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        return MATCH_ALL

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)

    async def async_will_remove_from_hass(self) -> None:
        conversation.async_unset_agent(self.hass, self.entry)
        await super().async_will_remove_from_hass()

    async def async_process(self, user_input: conversation.ConversationInput) -> conversation.ConversationResult:
        with async_get_chat_session(self.hass, user_input.conversation_id) as session:
            conversation_id = session.conversation_id
        data = self.entry.data
        request = client.converse_request(
            user_input.text, token=data[CONF_TOKEN], conversation_id=conversation_id,
            device_id=data[CONF_DEVICE_ID],
        )
        try:
            async with async_get_clientsession(self.hass).post(
                data[CONF_URL] + request.path, data=request.body, headers=request.headers,
                timeout=aiohttp.ClientTimeout(total=TIMEOUT_S),
            ) as response:
                answer = client.parse_answer(response.status, await response.read())
        except client.AuthError:
            _LOGGER.error("JARVIS refused the token: reconfigure the integration")
            answer = client.Answer(client.UNREACHABLE, False)
        except (aiohttp.ClientError, asyncio.TimeoutError) as err:
            _LOGGER.warning("JARVIS did not answer: %s", err)
            answer = client.Answer(client.UNREACHABLE, False)

        response = intent.IntentResponse(language=user_input.language)
        response.async_set_speech(answer.speech)
        return conversation.ConversationResult(
            response=response,
            conversation_id=conversation_id,
            continue_conversation=answer.continue_conversation,
        )
