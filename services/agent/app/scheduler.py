from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.asyncio import AsyncIOScheduler

_scheduler: AsyncIOScheduler | None = None


def get_scheduler() -> AsyncIOScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = AsyncIOScheduler()
        _scheduler.start()
    return _scheduler


async def schedule_workflow_run(working_directory: str, seconds_from_now: int) -> str:
    """Schedules a project-start workflow run. A run that hits an approval
    gate just pauses like any other -- durably checkpointed, discoverable
    via workflow.list_pending, resumable whenever the user next opens the
    chat. No separate approval channel for unattended runs."""
    from .workflows import get_workflow_runner

    thread_id = f"scheduled-{uuid.uuid4().hex[:8]}"
    run_date = datetime.now(timezone.utc) + timedelta(seconds=seconds_from_now)

    async def _job() -> None:
        runner = get_workflow_runner()
        await runner.run(thread_id, working_directory)

    get_scheduler().add_job(_job, "date", run_date=run_date, id=thread_id)
    return thread_id
