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

# Tool names whose execution is a multi-step workflow with a dynamic,
# mid-run approval gate rather than a single static risk level -- handled
# specially in _execute_tool_call instead of going through the normal
# policy-then-dispatch path.
WORKFLOW_TOOL_NAMES = {"workflow.start_project"}

# Tool names that replay a saved sequence of other tool calls. Each step is
# re-dispatched through _execute_tool_call itself (recursively), so it gets
# its own real policy evaluation and approval gate -- a routine someone
# saved doesn't get to skip approval just because it was pre-recorded.
ROUTINE_TOOL_NAMES = {"routine.run"}

# Same execution shape as ROUTINE_TOOL_NAMES (a saved ordered list of steps,
# each individually gated), but a workspace also carries a description and
# associated project paths, so starting one surfaces relevant semantic-memory
# notes alongside the step results.
WORKSPACE_TOOL_NAMES = {"workspace.start"}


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
        messages: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt()}, *session.history]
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

    def _system_prompt(self) -> str:
        # Preferences are cheap/structured, so they're always injected here;
        # semantic memory stays tool-based (memory.recall) rather than
        # auto-injected every turn, to avoid an embedding-model call on the
        # latency path of every single message.
        from .memory import get_preferences_store

        preferences = get_preferences_store().get_all()
        if not preferences:
            return SYSTEM_PROMPT

        preferences_text = "; ".join(f"{key}={value}" for key, value in preferences.items())
        return f"{SYSTEM_PROMPT}\n\nKnown user preferences: {preferences_text}"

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

        if call.name in WORKFLOW_TOOL_NAMES:
            async for event in self._execute_workflow_tool_call(session, request_text, call, risk, started_at):
                yield event
            return

        if call.name in ROUTINE_TOOL_NAMES:
            async for event in self._execute_routine_tool_call(session, request_text, call, risk, started_at):
                yield event
            return

        if call.name in WORKSPACE_TOOL_NAMES:
            async for event in self._execute_workspace_tool_call(session, request_text, call, risk, started_at):
                yield event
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

    async def _execute_workflow_tool_call(
        self,
        session: ChatSession,
        request_text: str,
        call: ToolCallRequest,
        risk: int,
        started_at: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Runs a workflow tool to completion, pausing at (possibly several)
        approval gates along the way. Reuses the exact same approval_required
        / session.new_approval_future mechanism every other tool already
        uses, keyed on the same call.id, so this shows up in the UI as one
        timeline entry that transitions started -> pending-approval ->
        resolved -- no new protocol or UI needed. Approval here is dynamic
        (discovered by actually running the graph), which the static
        risk-level model on every other tool has no way to express."""
        from .workflows import get_workflow_runner

        spec = self._registry.get(call.name)
        if spec is None:
            result = ToolResult(success=False, output=f"Unknown tool: {call.name}")
            self._audit(request_text, call, risk, approved=None, started_at=started_at, result=result)
            yield {"type": "tool_call_result", "payload": {"call_id": call.id, "success": False, "output": result.output}}
            return

        try:
            args = spec.args_model.model_validate(call.arguments)
        except Exception as exc:
            result = ToolResult(success=False, output=f"Invalid arguments: {exc}")
            self._audit(request_text, call, risk, approved=None, started_at=started_at, result=result)
            yield {"type": "tool_call_result", "payload": {"call_id": call.id, "success": False, "output": result.output}}
            return

        runner = get_workflow_runner()
        event = await runner.run(call.id, args.working_directory)

        approved_by_user: bool | None = None
        while event["status"] == "interrupted":
            future = session.new_approval_future(call.id)
            yield {
                "type": "approval_required",
                "payload": {
                    "call_id": call.id,
                    "tool": call.name,
                    "arguments": call.arguments,
                    "risk": risk,
                    "question": event["question"],
                },
            }
            approved_by_user = await future
            event = await runner.resume(call.id, approved_by_user)

        success = event["status"] == "completed" and not event.get("error")
        output = "\n".join(event.get("steps", [])) or event["status"]
        result = ToolResult(success=success, output=output, data={"status": event["status"]})
        self._audit(request_text, call, risk, approved=approved_by_user, started_at=started_at, result=result)
        yield {
            "type": "tool_call_result",
            "payload": {"call_id": call.id, "success": result.success, "output": result.output, "data": result.data},
        }

    async def _execute_routine_tool_call(
        self,
        session: ChatSession,
        request_text: str,
        call: ToolCallRequest,
        risk: int,
        started_at: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Replays a saved routine's steps via _execute_step_sequence -- a
        routine is just a flat list of steps with no branching, so it
        doesn't need a second LangGraph workflow, and each step gets its own
        real approval gate this way for free."""
        from .memory import get_routines_store

        spec = self._registry.get(call.name)
        try:
            args = spec.args_model.model_validate(call.arguments)
        except Exception as exc:
            result = ToolResult(success=False, output=f"Invalid arguments: {exc}")
            self._audit(request_text, call, risk, approved=None, started_at=started_at, result=result)
            yield {"type": "tool_call_result", "payload": {"call_id": call.id, "success": False, "output": result.output}}
            return

        steps = get_routines_store().get(args.name)
        if steps is None:
            result = ToolResult(success=False, output=f"No routine named {args.name!r}.")
            self._audit(request_text, call, risk, approved=None, started_at=started_at, result=result)
            yield {"type": "tool_call_result", "payload": {"call_id": call.id, "success": False, "output": result.output}}
            return

        async for event in self._execute_step_sequence(session, request_text, call, risk, started_at, steps):
            yield event

    async def _execute_workspace_tool_call(
        self,
        session: ChatSession,
        request_text: str,
        call: ToolCallRequest,
        risk: int,
        started_at: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Same step-sequence execution as a routine, plus: a workspace also
        carries project paths, so starting one surfaces a couple of relevant
        semantic-memory notes (common failures, environment requirements --
        Phase 7) alongside the step results. Deliberately not folded into
        every chat turn's system prompt (that's reserved for cheap,
        structured preferences) -- this is a couple of embedding calls on a
        deliberate, infrequent action, not the hot path."""
        from .memory import get_semantic_memory, get_workspaces_store

        spec = self._registry.get(call.name)
        try:
            args = spec.args_model.model_validate(call.arguments)
        except Exception as exc:
            result = ToolResult(success=False, output=f"Invalid arguments: {exc}")
            self._audit(request_text, call, risk, approved=None, started_at=started_at, result=result)
            yield {"type": "tool_call_result", "payload": {"call_id": call.id, "success": False, "output": result.output}}
            return

        workspace = get_workspaces_store().get(args.name)
        if workspace is None:
            result = ToolResult(success=False, output=f"No workspace named {args.name!r}.")
            self._audit(request_text, call, risk, approved=None, started_at=started_at, result=result)
            yield {"type": "tool_call_result", "payload": {"call_id": call.id, "success": False, "output": result.output}}
            return

        notes: list[str] = []
        semantic_memory = get_semantic_memory()
        for project_path in workspace.get("project_paths") or []:
            recalled = await semantic_memory.recall(
                "common failures and environment requirements", project_path=project_path, limit=2
            )
            notes.extend(f"[{project_path}] {item['text']}" for item in recalled)

        extra_output = ("Relevant notes:\n" + "\n".join(notes)) if notes else ""

        async for event in self._execute_step_sequence(
            session, request_text, call, risk, started_at, workspace["steps"], extra_output=extra_output
        ):
            yield event

    async def _execute_step_sequence(
        self,
        session: ChatSession,
        request_text: str,
        call: ToolCallRequest,
        risk: int,
        started_at: str,
        steps: list[dict[str, Any]],
        extra_output: str = "",
    ) -> AsyncIterator[dict[str, Any]]:
        """Shared by routine.run and workspace.start: replays an ordered
        list of {tool, arguments} steps by recursively calling
        _execute_tool_call for each one, so every step gets its own real
        policy evaluation and approval gate. Each step shows up in the
        timeline as its own entry (call.id is call.id:index), plus one more
        entry for this outer call summarizing the outcome."""
        step_results: list[dict[str, Any]] = []
        for index, step in enumerate(steps):
            step_call = ToolCallRequest(id=f"{call.id}:{index}", name=step["tool"], arguments=step.get("arguments", {}))
            async for event in self._execute_tool_call(session, request_text, step_call):
                yield event
                # Match on call_id, not just event type: a step that's
                # itself a workflow/routine/workspace tool emits its own
                # nested tool_call_result events for its sub-steps along the
                # way, which would otherwise misalign this summary.
                if event["type"] == "tool_call_result" and event["payload"]["call_id"] == step_call.id:
                    step_results.append(event["payload"])

        overall_success = all(item["success"] for item in step_results) if step_results else False
        summary = "\n".join(
            f"Step {index + 1} ({step['tool']}): {'ok' if item['success'] else 'failed'}"
            for index, (step, item) in enumerate(zip(steps, step_results))
        )
        summary = summary or "No steps."
        if extra_output:
            summary = f"{summary}\n\n{extra_output}"

        result = ToolResult(success=overall_success, output=summary, data={"step_count": len(step_results)})
        self._audit(request_text, call, risk, approved=None, started_at=started_at, result=result)
        yield {
            "type": "tool_call_result",
            "payload": {"call_id": call.id, "success": result.success, "output": result.output, "data": result.data},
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
