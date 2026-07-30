import json
import uuid

import pytest

import app.workflows.runner as workflow_runner_module
from app.tools.workflow_tools import (
    CancelArgs,
    EmptyArgs,
    StartProjectArgs,
    workflow_cancel,
    workflow_list_pending,
    workflow_start_project,
)
from app.workflows.runner import WorkflowRunner


@pytest.fixture(autouse=True)
async def fresh_workflow_runner(tmp_path):
    # Same event-loop-per-test issue as the browser session tests in Phase 5:
    # force a fresh runner (and fresh checkpoint db, not the real data dir)
    # per test instead of reusing the process-global singleton.
    runner = WorkflowRunner(tmp_path / "workflows.db")
    workflow_runner_module._runner = runner
    yield runner
    await runner.close()
    workflow_runner_module._runner = None


def _write_node_project(directory):
    (directory / "package.json").write_text(json.dumps({"name": "fixture", "scripts": {"start": "echo hi"}}))


@pytest.mark.timeout(30)
async def test_workflow_cancel_with_explicit_thread_id(tmp_path, fresh_workflow_runner):
    _write_node_project(tmp_path)
    thread_id = f"t-{uuid.uuid4().hex[:8]}"
    await fresh_workflow_runner.run(thread_id, str(tmp_path))

    result = await workflow_cancel(CancelArgs(thread_id=thread_id))
    assert result.success


@pytest.mark.timeout(30)
async def test_workflow_cancel_defaults_to_most_recent_pending(tmp_path, fresh_workflow_runner):
    _write_node_project(tmp_path)
    thread_id = f"t-{uuid.uuid4().hex[:8]}"
    await fresh_workflow_runner.run(thread_id, str(tmp_path))

    result = await workflow_cancel(CancelArgs())
    assert result.success


@pytest.mark.timeout(15)
async def test_workflow_cancel_no_pending_workflows():
    result = await workflow_cancel(CancelArgs())
    assert not result.success


@pytest.mark.timeout(30)
async def test_workflow_list_pending_reports_running_workflow(tmp_path, fresh_workflow_runner):
    _write_node_project(tmp_path)
    thread_id = f"t-{uuid.uuid4().hex[:8]}"
    await fresh_workflow_runner.run(thread_id, str(tmp_path))

    result = await workflow_list_pending(EmptyArgs())
    assert result.success
    assert any(item["thread_id"] == thread_id for item in result.data["pending"])


@pytest.mark.timeout(15)
async def test_workflow_start_project_standalone_completes_for_unknown_project(tmp_path, fresh_workflow_runner):
    result = await workflow_start_project(StartProjectArgs(working_directory=str(tmp_path)))
    assert result.data["status"] == "completed"
