"""Proves the orchestrator-level integration: a workflow tool call pauses
for a dynamic approval and resumes through the exact same session-level
approval mechanism every other tool uses -- the same mechanism the WS
deadlock fix (test_ws_concurrency.py) makes actually resolvable in the
real app.
"""

import json

import pytest

import app.workflows.runner as workflow_runner_module
from app.agent import AgentOrchestrator
from app.providers.base import ModelResponse, ToolCallRequest
from app.session import ChatSession
from app.workflows.runner import WorkflowRunner


@pytest.fixture(autouse=True)
async def fresh_workflow_runner(tmp_path):
    runner = WorkflowRunner(tmp_path / "workflows.db")
    workflow_runner_module._runner = runner
    yield runner
    await runner.close()
    workflow_runner_module._runner = None


class ScriptedWorkflowProvider:
    def __init__(self, working_directory: str) -> None:
        self._working_directory = working_directory
        self.call_count = 0

    async def generate(self, messages, tools) -> ModelResponse:
        self.call_count += 1
        if self.call_count == 1:
            return ModelResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="wf-1",
                        name="workflow.start_project",
                        arguments={"working_directory": self._working_directory},
                    )
                ],
            )
        return ModelResponse(content="All set.", tool_calls=[])


@pytest.mark.timeout(30)
async def test_workflow_pauses_and_resumes_through_the_orchestrator(tmp_path):
    (tmp_path / "package.json").write_text(json.dumps({"name": "fixture", "scripts": {"start": "echo started-ok"}}))

    provider = ScriptedWorkflowProvider(str(tmp_path))
    orchestrator = AgentOrchestrator(provider=provider)
    session = ChatSession()

    events = []
    async for event in orchestrator.handle_user_message(session, "start my project"):
        events.append(event)
        if event["type"] == "approval_required":
            session.resolve_approval(event["payload"]["call_id"], True)

    event_types = [event["type"] for event in events]
    assert "tool_call_started" in event_types
    assert "approval_required" in event_types

    result_event = next(event for event in events if event["type"] == "tool_call_result")
    assert result_event["payload"]["success"]
    assert result_event["payload"]["data"]["status"] == "completed"
