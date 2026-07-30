from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .registry import ToolResult, tool


class EmptyArgs(BaseModel):
    pass


class SetPreferenceArgs(BaseModel):
    key: str = Field(description="Preference key, e.g. 'preferred_editor'")
    value: str = Field(description="Preference value")


@tool(
    name="memory.set_preference",
    description="Remember a user preference (e.g. preferred editor, shell, browser).",
    args_model=SetPreferenceArgs,
)
async def memory_set_preference(args: SetPreferenceArgs) -> ToolResult:
    from ..memory import get_preferences_store

    get_preferences_store().set(args.key, args.value)
    return ToolResult(success=True, output=f"Remembered {args.key} = {args.value!r}.")


@tool(name="memory.get_preferences", description="List all remembered user preferences.", args_model=EmptyArgs)
async def memory_get_preferences(args: EmptyArgs) -> ToolResult:
    from ..memory import get_preferences_store

    preferences = get_preferences_store().get_all()
    if not preferences:
        return ToolResult(success=True, output="No preferences remembered yet.", data={"preferences": {}})

    summary = "\n".join(f"- {key}: {value}" for key, value in preferences.items())
    return ToolResult(success=True, output=summary, data={"preferences": preferences})


class RememberArgs(BaseModel):
    text: str = Field(description="Note to remember")
    project_path: str | None = Field(default=None, description="Tag this note to a specific project")


@tool(
    name="memory.remember",
    description="Remember an arbitrary note for later semantic recall, optionally tied to a project.",
    args_model=RememberArgs,
)
async def memory_remember(args: RememberArgs) -> ToolResult:
    from ..memory import get_semantic_memory

    note_id = await get_semantic_memory().remember(args.text, args.project_path)
    return ToolResult(success=True, output="Remembered.", data={"id": note_id})


class RecallArgs(BaseModel):
    query: str = Field(description="What to recall")
    project_path: str | None = Field(default=None, description="Limit to notes tagged with this project")
    limit: int = Field(default=5, ge=1, le=20)


@tool(name="memory.recall", description="Semantically search remembered notes.", args_model=RecallArgs)
async def memory_recall(args: RecallArgs) -> ToolResult:
    from ..memory import get_semantic_memory

    results = await get_semantic_memory().recall(args.query, args.project_path, args.limit)
    if not results:
        return ToolResult(success=True, output="Nothing relevant remembered.", data={"results": []})

    summary = "\n".join(f"- {item['text']}" for item in results)
    return ToolResult(success=True, output=summary, data={"results": results})


class RoutineStepModel(BaseModel):
    tool: str = Field(description="Tool name, e.g. 'application.open'")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments for that tool")


class SaveRoutineArgs(BaseModel):
    name: str = Field(description="Routine name")
    steps: list[RoutineStepModel] = Field(min_length=1, description="Ordered tool calls this routine replays")


@tool(
    name="routine.save",
    description="Save a named sequence of tool calls as a reusable routine.",
    args_model=SaveRoutineArgs,
)
async def routine_save(args: SaveRoutineArgs) -> ToolResult:
    from ..memory import get_routines_store

    get_routines_store().save(args.name, [step.model_dump() for step in args.steps])
    return ToolResult(success=True, output=f"Saved routine {args.name!r} with {len(args.steps)} step(s).")


@tool(name="routine.list", description="List saved routines.", args_model=EmptyArgs)
async def routine_list(args: EmptyArgs) -> ToolResult:
    from ..memory import get_routines_store

    names = get_routines_store().list()
    if not names:
        return ToolResult(success=True, output="No routines saved yet.", data={"routines": []})
    return ToolResult(success=True, output="\n".join(f"- {name}" for name in names), data={"routines": names})


class RoutineNameArgs(BaseModel):
    name: str = Field(description="Routine name")


@tool(name="routine.delete", description="Delete a saved routine.", args_model=RoutineNameArgs)
async def routine_delete(args: RoutineNameArgs) -> ToolResult:
    from ..memory import get_routines_store

    deleted = get_routines_store().delete(args.name)
    if not deleted:
        return ToolResult(success=False, output=f"No routine named {args.name!r}.")
    return ToolResult(success=True, output=f"Deleted routine {args.name!r}.")


@tool(
    name="routine.run",
    description=(
        "Run a saved routine's steps in order. Each step is still gated by its own normal "
        "risk level and may ask for approval, exactly like calling it directly would."
    ),
    args_model=RoutineNameArgs,
    reversible=False,
)
async def routine_run(args: RoutineNameArgs) -> ToolResult:
    # Normally intercepted and driven step-by-step by AgentOrchestrator (see
    # agent.py's DYNAMIC_TOOL_NAMES), which replays each step through
    # _execute_tool_call with real approval gating. This direct-dispatch
    # path is a safe fallback for callers that bypass the orchestrator: it
    # confirms the routine exists but doesn't execute anything itself --
    # there's no session here to gate approvals against.
    from ..memory import get_routines_store

    steps = get_routines_store().get(args.name)
    if steps is None:
        return ToolResult(success=False, output=f"No routine named {args.name!r}.")

    return ToolResult(
        success=True,
        output=f"Routine {args.name!r} has {len(steps)} step(s); run it from the chat to execute them.",
        data={"steps": steps},
    )


class DetectCandidatesArgs(BaseModel):
    min_days: int = Field(default=3, ge=2, le=30)


@tool(
    name="routine.detect_candidates",
    description="Look for sets of applications repeatedly opened together around the same time of day, as routine suggestions.",
    args_model=DetectCandidatesArgs,
)
async def routine_detect_candidates(args: DetectCandidatesArgs) -> ToolResult:
    from ..config import get_settings
    from ..memory.pattern_detection import detect_routine_candidates

    candidates = detect_routine_candidates(get_settings().audit_log_path, min_days=args.min_days)
    if not candidates:
        return ToolResult(success=True, output="No repeated patterns found yet.", data={"candidates": []})

    summary = "\n".join(
        f"- {', '.join(item['applications'])} ({item['time_of_day']}, seen on {item['days_observed']} days)"
        for item in candidates
    )
    return ToolResult(success=True, output=summary, data={"candidates": candidates})
