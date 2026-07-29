"""Proves the WS deadlock fix in app/main.py: an approval_response sent
while a tool call is pending approval must actually resolve it. Before the
fix, handle_user_message was awaited inline in the receive loop, so the
only code that could ever call session.resolve_approval() (the next loop
iteration) could never run while a tool call was suspended waiting on
that exact resolution -- a genuine deadlock, reproduced in isolation
before this fix was written.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.providers.base import ModelResponse, ToolCallRequest


class ScriptedProvider:
    """A fake ModelProvider that requests one risk-2 tool call, then replies
    with plain text -- no real OPENAI_API_KEY needed for this test."""

    def __init__(self, *args, **kwargs) -> None:
        self.call_count = 0

    async def generate(self, messages, tools) -> ModelResponse:
        self.call_count += 1
        if self.call_count == 1:
            return ModelResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="call-1",
                        name="terminal.run",
                        arguments={
                            "executable": sys.executable,
                            "arguments": ["--version"],
                            "working_directory": str(Path.cwd()),
                        },
                    )
                ],
            )
        return ModelResponse(content="Done.", tool_calls=[])


@pytest.mark.timeout(20)
def test_approval_response_resolves_while_tool_call_is_pending():
    with patch("app.main.OpenAIProvider", ScriptedProvider):
        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "run python --version"})

            approval_event = None
            for _ in range(6):
                event = ws.receive_json()
                if event["type"] == "approval_required":
                    approval_event = event
                    break

            assert approval_event is not None, "expected an approval_required event"

            # This is exactly the message that used to be undeliverable
            # while handle_user_message was blocked awaiting this same
            # future -- it must actually get processed now.
            ws.send_json(
                {
                    "type": "approval_response",
                    "call_id": approval_event["payload"]["call_id"],
                    "approved": True,
                }
            )

            saw_result = False
            saw_done = False
            for _ in range(6):
                event = ws.receive_json()
                if event["type"] == "tool_call_result":
                    saw_result = True
                if event["type"] == "done":
                    saw_done = True
                    break

            assert saw_result
            assert saw_done


@pytest.mark.timeout(20)
def test_second_user_message_while_one_is_active_gets_a_clear_error():
    with patch("app.main.OpenAIProvider", ScriptedProvider):
        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_message", "text": "run python --version"})
            # Sent before the first turn's approval is resolved -- the first
            # turn is still active.
            ws.send_json({"type": "user_message", "text": "a second message"})

            saw_busy_error = False
            for _ in range(6):
                event = ws.receive_json()
                if event["type"] == "error" and "processing" in event["payload"]["message"].lower():
                    saw_busy_error = True
                    break

            assert saw_busy_error
