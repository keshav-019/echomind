from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, Field

from ..smarthome import HomeAssistantNotConfiguredError, get_home_assistant_client
from .registry import ToolResult, tool


def _friendly_summary(entity: dict[str, Any]) -> str:
    name = (entity.get("attributes") or {}).get("friendly_name", entity.get("entity_id"))
    return f"{name} ({entity.get('entity_id')}): {entity.get('state')}"


class ListDevicesArgs(BaseModel):
    domain: str | None = Field(default=None, description="Only include entities in this domain, e.g. 'light', 'fan'")


@tool(
    name="smarthome.list_devices",
    description="List Home Assistant devices/entities and their current state.",
    args_model=ListDevicesArgs,
)
async def smarthome_list_devices(args: ListDevicesArgs) -> ToolResult:
    try:
        states = await get_home_assistant_client().list_states()
    except HomeAssistantNotConfiguredError as exc:
        return ToolResult(success=False, output=str(exc))
    except httpx.HTTPError as exc:
        return ToolResult(success=False, output=f"Home Assistant request failed: {exc}")

    if args.domain:
        states = [state for state in states if state.get("entity_id", "").startswith(f"{args.domain}.")]

    if not states:
        return ToolResult(success=True, output="No matching devices found.", data={"devices": []})

    summary = "\n".join(_friendly_summary(state) for state in states)
    return ToolResult(success=True, output=summary, data={"devices": states})


class GetStateArgs(BaseModel):
    entity_id: str = Field(description="Entity id, e.g. 'light.kitchen'")


@tool(name="smarthome.get_state", description="Get a Home Assistant entity's current state.", args_model=GetStateArgs)
async def smarthome_get_state(args: GetStateArgs) -> ToolResult:
    try:
        state = await get_home_assistant_client().get_state(args.entity_id)
    except HomeAssistantNotConfiguredError as exc:
        return ToolResult(success=False, output=str(exc))
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return ToolResult(success=False, output=f"No such entity: {args.entity_id}")
        return ToolResult(success=False, output=f"Home Assistant request failed: {exc}")
    except httpx.HTTPError as exc:
        return ToolResult(success=False, output=f"Home Assistant request failed: {exc}")

    return ToolResult(success=True, output=_friendly_summary(state), data=state)


class CallServiceArgs(BaseModel):
    domain: str = Field(description="Service domain, e.g. 'light', 'fan', 'lock'")
    service: str = Field(description="Service name, e.g. 'turn_on', 'turn_off', 'set_percentage'")
    entity_id: str = Field(description="Entity to target, e.g. 'light.kitchen'")
    service_data: dict[str, Any] = Field(
        default_factory=dict, description="Extra service parameters, e.g. {'brightness': 128}"
    )


@tool(
    name="smarthome.call_service",
    description=(
        "Call a Home Assistant service on an entity, e.g. light.turn_on, fan.set_percentage, "
        "lock.lock. Security-sensitive domains (locks, alarms, cameras, garage doors) always "
        "require your approval regardless of the service."
    ),
    args_model=CallServiceArgs,
)
async def smarthome_call_service(args: CallServiceArgs) -> ToolResult:
    try:
        result = await get_home_assistant_client().call_service(
            args.domain, args.service, args.entity_id, args.service_data or None
        )
    except HomeAssistantNotConfiguredError as exc:
        return ToolResult(success=False, output=str(exc))
    except httpx.HTTPError as exc:
        return ToolResult(success=False, output=f"Home Assistant request failed: {exc}")

    return ToolResult(
        success=True,
        output=f"Called {args.domain}.{args.service} on {args.entity_id}.",
        data={"result": result},
    )
