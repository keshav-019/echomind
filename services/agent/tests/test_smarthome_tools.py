import httpx
import pytest

import app.smarthome.client as client_module
from app.smarthome.client import HomeAssistantClient
from app.tools.smarthome_tools import (
    CallServiceArgs,
    GetStateArgs,
    ListDevicesArgs,
    smarthome_call_service,
    smarthome_get_state,
    smarthome_list_devices,
)

FAKE_STATES = [
    {"entity_id": "light.kitchen", "state": "on", "attributes": {"friendly_name": "Kitchen Light"}},
    {"entity_id": "fan.bedroom", "state": "off", "attributes": {"friendly_name": "Bedroom Fan"}},
]


def _handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/states":
        return httpx.Response(200, json=FAKE_STATES)
    if request.url.path == "/api/states/light.kitchen":
        return httpx.Response(200, json=FAKE_STATES[0])
    if request.url.path == "/api/services/light/turn_off":
        return httpx.Response(200, json=[{"entity_id": "light.kitchen", "state": "off"}])
    return httpx.Response(404)


@pytest.fixture(autouse=True)
def fresh_ha_client():
    client_module._client = HomeAssistantClient(
        "http://ha.local:8123", "faketoken", transport=httpx.MockTransport(_handler)
    )
    yield
    client_module._client = None


async def test_list_devices_returns_all():
    result = await smarthome_list_devices(ListDevicesArgs())
    assert result.success
    assert len(result.data["devices"]) == 2


async def test_list_devices_filters_by_domain():
    result = await smarthome_list_devices(ListDevicesArgs(domain="fan"))
    assert result.success
    assert [d["entity_id"] for d in result.data["devices"]] == ["fan.bedroom"]


async def test_get_state():
    result = await smarthome_get_state(GetStateArgs(entity_id="light.kitchen"))
    assert result.success
    assert "Kitchen Light" in result.output


async def test_get_state_missing_entity_fails_cleanly():
    result = await smarthome_get_state(GetStateArgs(entity_id="light.missing"))
    assert not result.success


async def test_call_service():
    result = await smarthome_call_service(
        CallServiceArgs(domain="light", service="turn_off", entity_id="light.kitchen")
    )
    assert result.success


async def test_tools_report_clean_error_when_not_configured():
    client_module._client = HomeAssistantClient("", "")

    result = await smarthome_list_devices(ListDevicesArgs())

    assert not result.success
    assert "isn't configured" in result.output.lower()
