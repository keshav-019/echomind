from __future__ import annotations

from typing import Any

import httpx


class HomeAssistantNotConfiguredError(RuntimeError):
    pass


class HomeAssistantClient:
    """Thin wrapper over Home Assistant's REST API. EchoMind is the reasoning
    layer; Home Assistant remains the device-control layer -- this client
    just calls its documented, stable REST contract (GET /api/states,
    GET /api/states/<entity_id>, POST /api/services/<domain>/<service>)."""

    def __init__(self, base_url: str, token: str, transport: httpx.BaseTransport | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _ensure_configured(self) -> None:
        if not self._base_url or not self._token:
            raise HomeAssistantNotConfiguredError(
                "Home Assistant isn't configured. Set HOME_ASSISTANT_URL and "
                "HOME_ASSISTANT_TOKEN in services/agent/.env."
            )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=10.0,
                transport=self._transport,
            )
        return self._client

    async def list_states(self) -> list[dict[str, Any]]:
        self._ensure_configured()
        response = await self._get_client().get("/api/states")
        response.raise_for_status()
        return response.json()

    async def get_state(self, entity_id: str) -> dict[str, Any]:
        self._ensure_configured()
        response = await self._get_client().get(f"/api/states/{entity_id}")
        response.raise_for_status()
        return response.json()

    async def call_service(
        self, domain: str, service: str, entity_id: str, service_data: dict[str, Any] | None = None
    ) -> Any:
        self._ensure_configured()
        payload = {"entity_id": entity_id, **(service_data or {})}
        response = await self._get_client().post(f"/api/services/{domain}/{service}", json=payload)
        response.raise_for_status()
        return response.json()

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


_client: HomeAssistantClient | None = None


def get_home_assistant_client() -> HomeAssistantClient:
    global _client
    if _client is None:
        from ..config import get_settings

        settings = get_settings()
        _client = HomeAssistantClient(settings.home_assistant_url, settings.home_assistant_token)
    return _client
