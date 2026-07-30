from __future__ import annotations

import uuid

from pydantic import BaseModel, Field

from .registry import ToolResult, tool


class StartProjectArgs(BaseModel):
    working_directory: str = Field(description="Project root to detect, install, and start")


@tool(
    name="workflow.start_project",
    description=(
        "Run the full project-start workflow: detect the project type, install "
        "dependencies if needed (asking for approval first), start it, and verify "
        "it's healthy. May pause partway through awaiting your approval."
    ),
    args_model=StartProjectArgs,
)
async def workflow_start_project(args: StartProjectArgs) -> ToolResult:
    # Normally intercepted and driven interactively by AgentOrchestrator
    # (see agent.py's WORKFLOW_TOOL_NAMES), which resolves approval gates
    # against the live chat session. This direct-dispatch path is a safe
    # fallback for callers that bypass the orchestrator: it never blocks
    # waiting for an approval that has nowhere to come from.
    from ..workflows import get_workflow_runner

    runner = get_workflow_runner()
    event = await runner.run(str(uuid.uuid4()), args.working_directory)

    if event["status"] == "interrupted":
        return ToolResult(
            success=True,
            output="Workflow paused awaiting approval. Use workflow.list_pending to find it.",
            data={"status": "interrupted"},
        )

    success = event["status"] == "completed" and not event.get("error")
    output = "\n".join(event.get("steps", [])) or event["status"]
    return ToolResult(success=success, output=output, data={"status": event["status"]})


class CancelArgs(BaseModel):
    thread_id: str | None = Field(
        default=None, description="Workflow to cancel; defaults to the most recently paused one if omitted"
    )


@tool(
    name="workflow.cancel",
    description="Cancel a workflow that's currently paused awaiting your approval.",
    args_model=CancelArgs,
)
async def workflow_cancel(args: CancelArgs) -> ToolResult:
    from ..workflows import get_workflow_runner

    runner = get_workflow_runner()
    thread_id = args.thread_id
    if thread_id is None:
        pending = await runner.list_pending()
        if not pending:
            return ToolResult(success=False, output="No workflows are currently awaiting approval.")
        thread_id = pending[-1]["thread_id"]

    cancelled = await runner.cancel(thread_id)
    if not cancelled:
        return ToolResult(success=False, output=f"No paused workflow found for thread {thread_id!r}.")
    return ToolResult(success=True, output=f"Cancelled workflow {thread_id!r}.")


class EmptyArgs(BaseModel):
    pass


@tool(
    name="workflow.list_pending",
    description="List workflows currently paused awaiting approval (including ones a scheduled run left waiting).",
    args_model=EmptyArgs,
)
async def workflow_list_pending(args: EmptyArgs) -> ToolResult:
    from ..workflows import get_workflow_runner

    runner = get_workflow_runner()
    pending = await runner.list_pending()

    if not pending:
        return ToolResult(success=True, output="No workflows are currently awaiting approval.", data={"pending": []})

    summary = "\n".join(f"- {item['thread_id']}: {item['working_directory']}" for item in pending)
    return ToolResult(success=True, output=summary, data={"pending": pending})


class ScheduleWorkflowRunArgs(BaseModel):
    working_directory: str = Field(description="Project root for the scheduled project-start workflow")
    seconds_from_now: int = Field(ge=1, le=86400, description="Delay before running, in seconds")


@tool(
    name="schedule.create_workflow_run",
    description=(
        "Schedule the project-start workflow to run after a delay. If it needs approval, "
        "it pauses just like an interactive run and shows up in workflow.list_pending."
    ),
    args_model=ScheduleWorkflowRunArgs,
)
async def schedule_create_workflow_run(args: ScheduleWorkflowRunArgs) -> ToolResult:
    from ..scheduler import schedule_workflow_run

    thread_id = await schedule_workflow_run(args.working_directory, args.seconds_from_now)
    return ToolResult(
        success=True,
        output=f"Scheduled to run in {args.seconds_from_now}s (thread {thread_id!r}).",
        data={"thread_id": thread_id},
    )
