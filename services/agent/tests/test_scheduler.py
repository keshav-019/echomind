import asyncio
import json

import pytest

import app.scheduler as scheduler_module
import app.workflows.runner as workflow_runner_module
from app.scheduler import schedule_workflow_run
from app.workflows.runner import WorkflowRunner


@pytest.fixture(autouse=True)
async def fresh_scheduler_and_runner(tmp_path):
    # AsyncIOScheduler binds to the event loop it's started in -- same
    # per-test-event-loop issue as the browser/workflow-runner singletons,
    # so it gets the same fresh-instance-per-test treatment.
    scheduler_module._scheduler = None
    runner = WorkflowRunner(tmp_path / "workflows.db")
    workflow_runner_module._runner = runner
    yield runner
    if scheduler_module._scheduler is not None:
        scheduler_module._scheduler.shutdown(wait=False)
        scheduler_module._scheduler = None
    await runner.close()
    workflow_runner_module._runner = None


@pytest.mark.timeout(15)
async def test_scheduled_workflow_run_actually_fires(tmp_path, fresh_scheduler_and_runner):
    (tmp_path / "package.json").write_text(json.dumps({"name": "fixture", "scripts": {"start": "echo hi"}}))

    thread_id = await schedule_workflow_run(str(tmp_path), seconds_from_now=1)

    # Poll until the scheduled run has fired and hit its approval interrupt,
    # rather than sleeping a fixed guess at how long it takes.
    for _ in range(50):
        pending = await fresh_scheduler_and_runner.list_pending()
        if any(item["thread_id"] == thread_id for item in pending):
            return
        await asyncio.sleep(0.2)

    pytest.fail("Scheduled workflow run never fired")
