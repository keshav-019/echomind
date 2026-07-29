import json
import uuid

import pytest

from app.workflows.runner import WorkflowRunner


@pytest.fixture
async def runner(tmp_path):
    instance = WorkflowRunner(tmp_path / "workflows.db")
    yield instance
    await instance.close()


def _write_node_project(directory, start_script="echo started-ok"):
    (directory / "package.json").write_text(json.dumps({"name": "fixture", "scripts": {"start": start_script}}))


@pytest.mark.timeout(30)
async def test_needs_install_path_interrupts_then_completes(tmp_path, runner):
    _write_node_project(tmp_path)
    thread_id = f"t-{uuid.uuid4().hex[:8]}"

    event = await runner.run(thread_id, str(tmp_path))
    assert event["status"] == "interrupted"
    assert "install" in event["question"]["question"].lower()

    event2 = await runner.resume(thread_id, True)
    assert event2["status"] == "completed"
    assert event2["error"] is None
    assert any("Started" in step for step in event2["steps"])


@pytest.mark.timeout(30)
async def test_declining_install_cancels(tmp_path, runner):
    _write_node_project(tmp_path)
    thread_id = f"t-{uuid.uuid4().hex[:8]}"

    await runner.run(thread_id, str(tmp_path))
    event = await runner.resume(thread_id, False)

    assert event["status"] == "cancelled"


@pytest.mark.timeout(15)
async def test_unknown_project_skips_install_and_fails_start_cleanly(tmp_path, runner):
    thread_id = f"t-{uuid.uuid4().hex[:8]}"

    event = await runner.run(thread_id, str(tmp_path))

    assert event["status"] == "completed"
    assert event["error"] == "start_failed"
    assert any("Detected unknown project" in step for step in event["steps"])


@pytest.mark.timeout(30)
async def test_list_pending_reflects_interrupted_workflow(tmp_path, runner):
    _write_node_project(tmp_path)
    thread_id = f"t-{uuid.uuid4().hex[:8]}"

    await runner.run(thread_id, str(tmp_path))
    pending = await runner.list_pending()
    assert any(item["thread_id"] == thread_id for item in pending)

    await runner.resume(thread_id, True)
    pending_after = await runner.list_pending()
    assert not any(item["thread_id"] == thread_id for item in pending_after)


@pytest.mark.timeout(30)
async def test_cancel_resolves_a_paused_workflow(tmp_path, runner):
    _write_node_project(tmp_path)
    thread_id = f"t-{uuid.uuid4().hex[:8]}"

    await runner.run(thread_id, str(tmp_path))
    cancelled = await runner.cancel(thread_id)

    assert cancelled is True


@pytest.mark.timeout(15)
async def test_cancel_returns_false_for_unknown_thread(runner):
    cancelled = await runner.cancel("no-such-thread")
    assert cancelled is False
