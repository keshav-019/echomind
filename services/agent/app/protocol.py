from __future__ import annotations

from enum import Enum
from typing import Any, Union

from pydantic import BaseModel


class ClientMessageType(str, Enum):
    USER_MESSAGE = "user_message"
    APPROVAL_RESPONSE = "approval_response"


class ServerEventType(str, Enum):
    ASSISTANT_MESSAGE = "assistant_message"
    TOOL_CALL_STARTED = "tool_call_started"
    TOOL_CALL_RESULT = "tool_call_result"
    APPROVAL_REQUIRED = "approval_required"
    ERROR = "error"
    DONE = "done"


class UserMessage(BaseModel):
    type: ClientMessageType = ClientMessageType.USER_MESSAGE
    text: str


class ApprovalResponse(BaseModel):
    type: ClientMessageType = ClientMessageType.APPROVAL_RESPONSE
    call_id: str
    approved: bool


ClientMessage = Union[UserMessage, ApprovalResponse]


def parse_client_message(raw: dict[str, Any]) -> ClientMessage:
    msg_type = raw.get("type")
    if msg_type == ClientMessageType.USER_MESSAGE.value:
        return UserMessage.model_validate(raw)
    if msg_type == ClientMessageType.APPROVAL_RESPONSE.value:
        return ApprovalResponse.model_validate(raw)
    raise ValueError(f"Unknown message type: {msg_type!r}")
