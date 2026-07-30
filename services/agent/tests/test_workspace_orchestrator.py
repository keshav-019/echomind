"""Proves workspace.start's orchestrator integration: per-step approval
gating still works after extracting _execute_step_sequence (shared with
routine.run), and relevant semantic-memory notes for the workspace's
project paths actually surface in the result.
"""

import sys

import pytest

import app.memory.semantic as semantic_module
import app.memory.workspaces as workspaces_module
from app.agent import AgentOrchestrator
from app.memory.semantic import SemanticMemory
from app.memory.workspaces import WorkspacesStore
from app.providers.base import ModelResponse, ToolCallRequest
from app.session import ChatSession


@pytest.fixture(autouse=True)
def fresh_workspaces_store(tmp_path):
    workspaces_module._store = WorkspacesStore(tmp_path / "workspaces.json")
    yield
    workspaces_module._store = None


@pytest.fixture(autouse=True)
def fresh_semantic_memory(tmp_path):
    instance = SemanticMemory(tmp_path / "memory.db")
    semantic_module._memory = instance
    yield instance
    instance.close()
    semantic_module._memory = None


class ScriptedWorkspaceProvider:
    def __init__(self) -> None:
        self.call_count = 0

    async def generate(self, messages, tools) -> ModelResponse:
        self.call_count += 1
        if self.call_count == 1:
            return ModelResponse(
                content=None,
                tool_calls=[ToolCallRequest(id="w1", name="workspace.start", arguments={"name": "CareerOS"})],
            )
        return ModelResponse(content="Done.", tool_calls=[])


@pytest.mark.timeout(60)
async def test_workspace_start_gates_each_step_and_surfaces_relevant_notes(tmp_path):
    project_path = str(tmp_path / "careeros")

    await semantic_module.get_semantic_memory().remember(
        "The backend fails to start if REDIS_URL is not set.", project_path=project_path
    )
    # A note for an unrelated project should NOT show up.
    await semantic_module.get_semantic_memory().remember(
        "Unrelated project needs a .env file.", project_path=str(tmp_path / "other-project")
    )

    workspaces_module.get_workspaces_store().save(
        "CareerOS",
        "Full dev stack",
        [project_path],
        [
            {"tool": "system.info", "arguments": {}},
            {
                "tool": "terminal.run",
                "arguments": {
                    "executable": sys.executable,
                    "arguments": ["--version"],
                    "working_directory": str(tmp_path),
                },
            },
        ],
    )

    orchestrator = AgentOrchestrator(provider=ScriptedWorkspaceProvider())
    session = ChatSession()

    events = []
    async for event in orchestrator.handle_user_message(session, "start my CareerOS workspace"):
        events.append(event)
        if event["type"] == "approval_required":
            session.resolve_approval(event["payload"]["call_id"], True)

    approval_events = [e for e in events if e["type"] == "approval_required"]
    assert len(approval_events) == 1
    assert approval_events[0]["payload"]["call_id"] == "w1:1"

    step_results = {e["payload"]["call_id"]: e["payload"] for e in events if e["type"] == "tool_call_result"}
    assert step_results["w1:0"]["success"]
    assert step_results["w1:1"]["success"]
    assert step_results["w1"]["success"]
    assert "REDIS_URL" in step_results["w1"]["output"]
    assert ".env file" not in step_results["w1"]["output"]


@pytest.mark.timeout(30)
async def test_workspace_start_missing_workspace_fails_cleanly():
    orchestrator = AgentOrchestrator(provider=ScriptedWorkspaceProvider())
    session = ChatSession()

    events = []
    async for event in orchestrator.handle_user_message(session, "start my CareerOS workspace"):
        events.append(event)

    result_event = next(e for e in events if e["type"] == "tool_call_result" and e["payload"]["call_id"] == "w1")
    assert not result_event["payload"]["success"]
