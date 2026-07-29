from __future__ import annotations

import json
from typing import Any, AsyncIterator

from .audit import AuditRecord, get_audit_logger, now_iso
from .policy import PolicyEngine, get_policy_engine
from .providers.base import ModelProvider, ToolCallRequest
from .session import ChatSession
from .tools.registry import ToolRegistry, ToolResult, default_registry

SYSTEM_PROMPT = (
    "You are EchoMind, a personal computing assistant with access to tools for "
    "inspecting and controlling the user's machine. Use a tool when the request "
    "needs real information or a real action; otherwise reply directly. Be concise."
)

MAX_TOOL_ITERATIONS = 6


class AgentOrchestrator:
    """A plain tool-calling loop: ask the model, run any requested tools, repeat."""

    def __init__(
        self,
        provider: ModelProvider,
        registry: ToolRegistry = default_registry,
        policy: PolicyEngine | None = None,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._policy = policy or get_policy_engine()

    async def handle_user_message(self, session: ChatSession, text: str) -> AsyncIterator[dict[str, Any]]:
        session.history.append({"role": "user", "content": text})
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, *session.history]
        tools = self._registry.as_openai_tools()

        for _ in range(MAX_TOOL_ITERATIONS):
            response = await self._provider.generate(messages, tools)

            if not response.tool_calls:
                session.history.append({"role": "assistant", "content": response.content or ""})
                yield {"type": "assistant_message", "payload": {"text": response.content or ""}}
                yield {"type": "done", "payload": {}}
                return

            assistant_msg = {
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in response.tool_calls
                ],
            }
            messages.append(assistant_msg)
            session.history.append(assistant_msg)

            for call in response.tool_calls:
                async for event in self._execute_tool_call(session, text, call):
                    if event["type"] == "tool_call_result":
                        tool_message = {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": event["payload"]["output"],
                        }
                        messages.append(tool_message)
                        session.history.append(tool_message)
                    yield event

        yield {"type": "error", "payload": {"message": "Reached maximum tool-call iterations."}}
        yield {"type": "done", "payload": {}}

    async def _execute_tool_call(
        self, session: ChatSession, request_text: str, call: ToolCallRequest
    ) -> AsyncIterator[dict[str, Any]]:
        decision = self._policy.evaluate(call.name, call.arguments)
        risk = int(decision.risk)
        started_at = now_iso()

        yield {
            "type": "tool_call_started",
            "payload": {"call_id": call.id, "tool": call.name, "arguments": call.arguments, "risk": risk},
        }

        if decision.blocked:
            result = ToolResult(success=False, output=decision.reason)
            self._audit(request_text, call, risk, approved=False, started_at=started_at, result=result)
            yield {
                "type": "tool_call_result",
                "payload": {"call_id": call.id, "success": False, "output": result.output},
            }
            return

        approved: bool | None = None
        if decision.requires_approval:
            future = session.new_approval_future(call.id)
            yield {
                "type": "approval_required",
                "payload": {"call_id": call.id, "tool": call.name, "arguments": call.arguments, "risk": risk},
            }
            approved = await future
            if not approved:
                result = ToolResult(success=False, output="Rejected by user.")
                self._audit(request_text, call, risk, approved=False, started_at=started_at, result=result)
                yield {
                    "type": "tool_call_result",
                    "payload": {"call_id": call.id, "success": False, "output": result.output},
                }
                return

        result = await self._registry.dispatch(call.name, call.arguments)
        self._audit(request_text, call, risk, approved=approved, started_at=started_at, result=result)
        yield {
            "type": "tool_call_result",
            "payload": {
                "call_id": call.id,
                "success": result.success,
                "output": result.output,
                "data": result.data,
            },
        }

    def _audit(
        self,
        request_text: str,
        call: ToolCallRequest,
        risk: int,
        approved: bool | None,
        started_at: str,
        result: ToolResult,
    ) -> None:
        spec = self._registry.get(call.name)
        get_audit_logger().record(
            AuditRecord(
                request=request_text,
                tool=call.name,
                arguments=call.arguments,
                risk=risk,
                approved_by_user=approved,
                started_at=started_at,
                completed_at=now_iso(),
                result=result.output,
                reversible=spec.reversible if spec else False,
            )
        )
