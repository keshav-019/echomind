from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TypedDict

import psutil
from langgraph.graph import END, StateGraph
from langgraph.types import RetryPolicy, interrupt

from ..tools._process import run_argv
from ..tools.project_tools import ProjectCommandArgs, ProjectInfo, _detect_project, project_start

# Directories that indicate a project's dependencies are already installed,
# per stack -- best-effort. Stacks with no reliable marker default to
# "needs install" so the graph asks rather than silently skipping a step
# that might actually be needed.
INSTALLED_MARKERS = {
    "node": "node_modules",
    "rust": "target",
}


class ProjectStartState(TypedDict):
    working_directory: str
    steps: list[str]
    project_type: str
    needs_install: bool
    pid: int | None
    health_ok: bool
    error: str | None


def _needs_install(cwd: Path, info: ProjectInfo) -> bool:
    if info.install_command is None:
        return False
    marker = INSTALLED_MARKERS.get(info.type)
    if marker is None:
        return True
    return not (cwd / marker).exists()


async def inspect_project(state: ProjectStartState) -> dict:
    cwd = Path(state["working_directory"])
    info = _detect_project(cwd)
    return {
        "steps": [*state["steps"], f"Detected {info.type} project."],
        "project_type": info.type,
        "needs_install": _needs_install(cwd, info),
    }


def route_after_inspect(state: ProjectStartState) -> str:
    if state["project_type"] == "unknown" or not state["needs_install"]:
        return "start_project"
    return "request_install_approval"


async def request_install_approval(state: ProjectStartState) -> dict:
    approved = interrupt(
        {
            "question": f"Install dependencies for this {state['project_type']} project?",
            "working_directory": state["working_directory"],
        }
    )
    if not approved:
        return {"steps": [*state["steps"], "Install declined; stopping."], "error": "cancelled"}
    return {"steps": [*state["steps"], "Install approved."]}


def route_after_approval(state: ProjectStartState) -> str:
    return END if state.get("error") else "install_dependencies"


async def install_dependencies(state: ProjectStartState) -> dict:
    cwd = Path(state["working_directory"])
    info = _detect_project(cwd)
    if not info.install_command:
        return {"steps": [*state["steps"], "No install command detected."], "error": "install_failed"}

    executable, *arguments = info.install_command
    result = await run_argv(executable, arguments, cwd, timeout_seconds=600)
    if not result.success:
        return {"steps": [*state["steps"], f"Install failed: {result.output[:200]}"], "error": "install_failed"}
    return {"steps": [*state["steps"], "Dependencies installed."]}


def route_after_install(state: ProjectStartState) -> str:
    return END if state.get("error") else "start_project"


async def start_project_node(state: ProjectStartState) -> dict:
    result = await project_start(ProjectCommandArgs(working_directory=state["working_directory"]))
    if not result.success:
        return {"steps": [*state["steps"], f"Start failed: {result.output[:200]}"], "error": "start_failed"}

    pid = result.data.get("pid") if result.data else None
    return {"steps": [*state["steps"], f"Started (pid {pid})."], "pid": pid}


async def verify_health(state: ProjectStartState) -> dict:
    pid = state.get("pid")
    if pid is None:
        return {"steps": [*state["steps"], "Nothing to verify (process completed immediately)."], "health_ok": True}

    await asyncio.sleep(2)
    alive = psutil.pid_exists(pid)
    return {
        "steps": [*state["steps"], f"Health check: process {'is running' if alive else 'is not running'}."],
        "health_ok": alive,
    }


def build_project_start_graph() -> StateGraph:
    builder = StateGraph(ProjectStartState)
    builder.add_node("inspect_project", inspect_project)
    builder.add_node("request_install_approval", request_install_approval)
    builder.add_node("install_dependencies", install_dependencies, retry_policy=RetryPolicy(max_attempts=2))
    builder.add_node("start_project", start_project_node)
    builder.add_node("verify_health", verify_health)

    builder.set_entry_point("inspect_project")
    builder.add_conditional_edges(
        "inspect_project",
        route_after_inspect,
        {"request_install_approval": "request_install_approval", "start_project": "start_project"},
    )
    builder.add_conditional_edges(
        "request_install_approval", route_after_approval, {"install_dependencies": "install_dependencies", END: END}
    )
    builder.add_conditional_edges("install_dependencies", route_after_install, {"start_project": "start_project", END: END})
    builder.add_edge("start_project", "verify_health")
    builder.add_edge("verify_health", END)

    return builder
