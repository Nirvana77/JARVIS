"""Set up the JARVIS agent: the brain's URL and the /converse token."""

from __future__ import annotations

import asyncio

import aiohttp
import voluptuous as vol

from homeassistant.config_entries import ConfigFlow, ConfigFlowResult
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from . import client
from .const import CONF_DEVICE_ID, CONF_TOKEN, CONF_URL, DEFAULT_DEVICE_ID, DEFAULT_URL, DOMAIN


class JarvisConfigFlow(ConfigFlow, domain=DOMAIN):
    VERSION = 1

    async def async_step_user(self, user_input: dict | None = None) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        if user_input is not None:
            url = user_input[CONF_URL].rstrip("/")
            request = client.check_request(user_input[CONF_TOKEN])
            try:
                async with async_get_clientsession(self.hass).post(
                    url + request.path, data=request.body, headers=request.headers,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as response:
                    status = response.status
            except (aiohttp.ClientError, asyncio.TimeoutError):
                errors["base"] = "cannot_connect"
            else:
                if status == 401:
                    errors["base"] = "invalid_auth"
                elif not client.token_ok(status):
                    errors["base"] = "cannot_connect"
            if not errors:
                device_id = user_input.get(CONF_DEVICE_ID) or DEFAULT_DEVICE_ID
                await self.async_set_unique_id(f"{url}#{device_id}")
                self._abort_if_unique_id_configured()
                return self.async_create_entry(
                    title=f"JARVIS ({device_id})",
                    data={CONF_URL: url, CONF_TOKEN: user_input[CONF_TOKEN],
                          CONF_DEVICE_ID: device_id},
                )
        schema = vol.Schema({
            vol.Required(CONF_URL, default=DEFAULT_URL): str,
            vol.Required(CONF_TOKEN): str,
            vol.Optional(CONF_DEVICE_ID, default=DEFAULT_DEVICE_ID): str,
        })
        return self.async_show_form(step_id="user", data_schema=schema, errors=errors)
