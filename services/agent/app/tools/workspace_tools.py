from __future__ import annotations

from pydantic import BaseModel, Field

from .memory_tools import EmptyArgs, RoutineStepModel
from .registry import ToolResult, tool


class SaveWorkspaceArgs(BaseModel):
    name: str = Field(description="Workspace name, e.g. 'CareerOS'")
    description: str = Field(default="", description="What this workspace is for")
    project_paths: list[str] = Field(
        default_factory=list, description="Project directories this workspace is tied to, for relevant-note recall"
    )
    steps: list[RoutineStepModel] = Field(
        min_length=1, description="Ordered tool calls that start this workspace's components"
    )


@tool(
    name="workspace.save",
    description=(
        "Save a named developer workspace: an ordered sequence of tool calls (e.g. start the "
        "database, start the backend, open the editor) plus the project paths it's tied to."
    ),
    args_model=SaveWorkspaceArgs,
)
async def workspace_save(args: SaveWorkspaceArgs) -> ToolResult:
    from ..memory import get_workspaces_store

    get_workspaces_store().save(
        args.name, args.description, args.project_paths, [step.model_dump() for step in args.steps]
    )
    return ToolResult(success=True, output=f"Saved workspace {args.name!r} with {len(args.steps)} step(s).")


@tool(name="workspace.list", description="List saved workspaces.", args_model=EmptyArgs)
async def workspace_list(args: EmptyArgs) -> ToolResult:
    from ..memory import get_workspaces_store

    names = get_workspaces_store().list()
    if not names:
        return ToolResult(success=True, output="No workspaces saved yet.", data={"workspaces": []})
    return ToolResult(success=True, output="\n".join(f"- {name}" for name in names), data={"workspaces": names})


class WorkspaceNameArgs(BaseModel):
    name: str = Field(description="Workspace name")


@tool(name="workspace.get", description="Show a saved workspace's description, project paths, and steps.", args_model=WorkspaceNameArgs)
async def workspace_get(args: WorkspaceNameArgs) -> ToolResult:
    from ..memory import get_workspaces_store

    workspace = get_workspaces_store().get(args.name)
    if workspace is None:
        return ToolResult(success=False, output=f"No workspace named {args.name!r}.")
    return ToolResult(success=True, output=f"{args.name}: {workspace.get('description') or '(no description)'}", data=workspace)


@tool(name="workspace.delete", description="Delete a saved workspace.", args_model=WorkspaceNameArgs)
async def workspace_delete(args: WorkspaceNameArgs) -> ToolResult:
    from ..memory import get_workspaces_store

    deleted = get_workspaces_store().delete(args.name)
    if not deleted:
        return ToolResult(success=False, output=f"No workspace named {args.name!r}.")
    return ToolResult(success=True, output=f"Deleted workspace {args.name!r}.")


@tool(
    name="workspace.start",
    description=(
        "Start a saved workspace's components in order (e.g. database, backend, editor). Each "
        "step is still gated by its own normal risk level and may ask for approval. Surfaces any "
        "relevant remembered notes (common failures, environment requirements) for its projects."
    ),
    args_model=WorkspaceNameArgs,
    reversible=False,
)
async def workspace_start(args: WorkspaceNameArgs) -> ToolResult:
    # Normally intercepted and driven step-by-step by AgentOrchestrator (see
    # agent.py's WORKSPACE_TOOL_NAMES), which replays each step through
    # _execute_tool_call with real approval gating. This direct-dispatch
    # path is a safe fallback for callers that bypass the orchestrator: it
    # confirms the workspace exists but doesn't execute anything itself --
    # there's no session here to gate approvals against.
    from ..memory import get_workspaces_store

    workspace = get_workspaces_store().get(args.name)
    if workspace is None:
        return ToolResult(success=False, output=f"No workspace named {args.name!r}.")

    steps = workspace.get("steps", [])
    return ToolResult(
        success=True,
        output=f"Workspace {args.name!r} has {len(steps)} step(s); run it from the chat to execute them.",
        data={"steps": steps},
    )
