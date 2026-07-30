import pytest

import app.memory.workspaces as workspaces_module
from app.memory.workspaces import WorkspacesStore
from app.tools.memory_tools import EmptyArgs, RoutineStepModel
from app.tools.workspace_tools import (
    SaveWorkspaceArgs,
    WorkspaceNameArgs,
    workspace_delete,
    workspace_get,
    workspace_list,
    workspace_save,
    workspace_start,
)


@pytest.fixture(autouse=True)
def fresh_workspaces_store(tmp_path):
    workspaces_module._store = WorkspacesStore(tmp_path / "workspaces.json")
    yield workspaces_module._store
    workspaces_module._store = None


async def test_save_and_list_workspaces():
    save_result = await workspace_save(
        SaveWorkspaceArgs(
            name="CareerOS",
            description="Full dev stack",
            project_paths=["C:/projects/careeros"],
            steps=[RoutineStepModel(tool="application.open", arguments={"application": "Code"})],
        )
    )
    assert save_result.success

    list_result = await workspace_list(EmptyArgs())
    assert list_result.success
    assert "CareerOS" in list_result.data["workspaces"]


async def test_get_workspace_returns_full_details():
    await workspace_save(
        SaveWorkspaceArgs(
            name="CareerOS",
            description="Full dev stack",
            project_paths=["C:/projects/careeros"],
            steps=[RoutineStepModel(tool="system.info", arguments={})],
        )
    )

    result = await workspace_get(WorkspaceNameArgs(name="CareerOS"))

    assert result.success
    assert result.data["description"] == "Full dev stack"
    assert result.data["project_paths"] == ["C:/projects/careeros"]


async def test_get_missing_workspace_fails_cleanly():
    result = await workspace_get(WorkspaceNameArgs(name="does-not-exist"))
    assert not result.success


async def test_delete_missing_workspace_fails_cleanly():
    result = await workspace_delete(WorkspaceNameArgs(name="does-not-exist"))
    assert not result.success


async def test_workspace_start_standalone_reports_steps_without_executing():
    await workspace_save(
        SaveWorkspaceArgs(name="CareerOS", steps=[RoutineStepModel(tool="system.info", arguments={})])
    )

    result = await workspace_start(WorkspaceNameArgs(name="CareerOS"))

    assert result.success
    assert result.data["steps"] == [{"tool": "system.info", "arguments": {}}]
