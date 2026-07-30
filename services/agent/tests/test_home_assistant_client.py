import httpx
import pytest

from app.smarthome.client import HomeAssistantClient, HomeAssistantNotConfiguredError

FAKE_STATES = [
    {"entity_id": "light.kitchen", "state": "on", "attributes": {"friendly_name": "Kitchen Light"}},
    {"entity_id": "lock.front_door", "state": "locked", "attributes": {"friendly_name": "Front Door"}},
]


def _handler(request: httpx.Request) -> httpx.Response:
    assert request.headers.get("authorization") == "Bearer faketoken"

    if request.url.path == "/api/states":
        return httpx.Response(200, json=FAKE_STATES)
    if request.url.path == "/api/states/light.kitchen":
        return httpx.Response(200, json=FAKE_STATES[0])
    if request.url.path == "/api/states/light.missing":
        return httpx.Response(404, json={"message": "Entity not found"})
    if request.url.path == "/api/services/light/turn_off":
        return httpx.Response(200, json=[{"entity_id": "light.kitchen", "state": "off"}])
    return httpx.Response(404)


@pytest.fixture
def client():
    instance = HomeAssistantClient("http://ha.local:8123", "faketoken", transport=httpx.MockTransport(_handler))
    yield instance


async def test_list_states(client):
    states = await client.list_states()
    assert states == FAKE_STATES


async def test_get_state(client):
    state = await client.get_state("light.kitchen")
    assert state["state"] == "on"


async def test_get_state_missing_entity_raises_http_error(client):
    with pytest.raises(httpx.HTTPStatusError):
        await client.get_state("light.missing")


async def test_call_service(client):
    result = await client.call_service("light", "turn_off", "light.kitchen")
    assert result == [{"entity_id": "light.kitchen", "state": "off"}]


async def test_unconfigured_client_raises_before_any_request():
    client = HomeAssistantClient("", "")
    with pytest.raises(HomeAssistantNotConfiguredError):
        await client.list_states()


async def test_missing_token_only_still_raises():
    client = HomeAssistantClient("http://ha.local:8123", "")
    with pytest.raises(HomeAssistantNotConfiguredError):
        await client.list_states()
