import sys

import pytest

import app.memory.routines as routines_module
from app.agent import AgentOrchestrator
from app.memory.routines import RoutinesStore
from app.providers.base import ModelResponse, ToolCallRequest
from app.session import ChatSession
from app.tools.memory_tools import (
    EmptyArgs,
    RoutineNameArgs,
    RoutineStepModel,
    SaveRoutineArgs,
    routine_delete,
    routine_list,
    routine_run,
    routine_save,
)


@pytest.fixture(autouse=True)
def fresh_routines_store(tmp_path):
    routines_module._store = RoutinesStore(tmp_path / "routines.json")
    yield routines_module._store
    routines_module._store = None


def test_routines_store_save_list_get_delete(tmp_path):
    store = RoutinesStore(tmp_path / "routines.json")

    store.save("morning", [{"tool": "application.open", "arguments": {"application": "Slack"}}])

    assert store.list() == ["morning"]
    assert store.get("morning") == [{"tool": "application.open", "arguments": {"application": "Slack"}}]
    assert store.delete("morning") is True
    assert store.delete("morning") is False
    assert store.list() == []


async def test_routine_save_and_list_tools():
    save_result = await routine_save(
        SaveRoutineArgs(
            name="morning",
            steps=[RoutineStepModel(tool="application.open", arguments={"application": "Slack"})],
        )
    )
    assert save_result.success

    list_result = await routine_list(EmptyArgs())
    assert list_result.success
    assert "morning" in list_result.data["routines"]


async def test_routine_delete_missing_routine_fails_cleanly():
    result = await routine_delete(RoutineNameArgs(name="does-not-exist"))
    assert not result.success


async def test_routine_run_standalone_reports_steps_without_executing():
    await routine_save(SaveRoutineArgs(name="morning", steps=[RoutineStepModel(tool="system.info", arguments={})]))

    result = await routine_run(RoutineNameArgs(name="morning"))

    assert result.success
    assert result.data["steps"] == [{"tool": "system.info", "arguments": {}}]


class ScriptedRoutineProvider:
    def __init__(self) -> None:
        self.call_count = 0

    async def generate(self, messages, tools) -> ModelResponse:
        self.call_count += 1
        if self.call_count == 1:
            return ModelResponse(
                content=None,
                tool_calls=[ToolCallRequest(id="r1", name="routine.run", arguments={"name": "morning"})],
            )
        return ModelResponse(content="Done.", tool_calls=[])


@pytest.mark.timeout(30)
async def test_routine_run_through_orchestrator_gates_each_step_individually(tmp_path):
    routines_module.get_routines_store().save(
        "morning",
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

    orchestrator = AgentOrchestrator(provider=ScriptedRoutineProvider())
    session = ChatSession()

    events = []
    async for event in orchestrator.handle_user_message(session, "run my morning routine"):
        events.append(event)
        if event["type"] == "approval_required":
            session.resolve_approval(event["payload"]["call_id"], True)

    # The read-only step (system.info) auto-executes; the risky step
    # (terminal.run) must have actually asked for approval.
    approval_events = [e for e in events if e["type"] == "approval_required"]
    assert len(approval_events) == 1
    assert approval_events[0]["payload"]["call_id"] == "r1:1"

    step_results = {e["payload"]["call_id"]: e["payload"] for e in events if e["type"] == "tool_call_result"}
    assert step_results["r1:0"]["success"]
    assert step_results["r1:1"]["success"]
    assert step_results["r1"]["success"]
