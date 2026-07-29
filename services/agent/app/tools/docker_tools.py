from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from ._process import resolve_cwd, run_argv
from .registry import ToolResult, tool

# docker ps / logs aren't tied to a project directory, so they run from a neutral cwd.
_NEUTRAL_CWD = Path.home()


class DockerListContainersArgs(BaseModel):
    all: bool = Field(default=True, description="Include stopped containers, not just running ones")


@tool(
    name="docker.list_containers",
    description="List Docker containers with id, name, image, and status.",
    args_model=DockerListContainersArgs,
)
async def docker_list_containers(args: DockerListContainersArgs) -> ToolResult:
    cmd_args = ["ps"]
    if args.all:
        cmd_args.append("-a")
    cmd_args.extend(["--format", "{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.Status}}"])
    return await run_argv("docker", cmd_args, _NEUTRAL_CWD, timeout_seconds=30)


class DockerInspectLogsArgs(BaseModel):
    container: str = Field(description="Container name or id")
    tail: int = Field(default=100, ge=1, le=2000)


@tool(
    name="docker.inspect_logs",
    description="Show the most recent log lines from a container.",
    args_model=DockerInspectLogsArgs,
)
async def docker_inspect_logs(args: DockerInspectLogsArgs) -> ToolResult:
    return await run_argv(
        "docker",
        ["logs", "--tail", str(args.tail), args.container],
        _NEUTRAL_CWD,
        timeout_seconds=30,
    )


class DockerComposeUpArgs(BaseModel):
    working_directory: str = Field(description="Directory containing docker-compose.yml")
    detached: bool = Field(default=True, description="Run containers in the background")


@tool(
    name="docker.compose_up",
    description="Start the services defined in docker-compose.yml.",
    args_model=DockerComposeUpArgs,
)
async def docker_compose_up(args: DockerComposeUpArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    cmd_args = ["compose", "up"]
    if args.detached:
        cmd_args.append("-d")
    return await run_argv("docker", cmd_args, cwd, timeout_seconds=180)


class DockerComposeDownArgs(BaseModel):
    working_directory: str = Field(description="Directory containing docker-compose.yml")


@tool(
    name="docker.compose_down",
    description="Stop and remove the services defined in docker-compose.yml.",
    args_model=DockerComposeDownArgs,
)
async def docker_compose_down(args: DockerComposeDownArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    return await run_argv("docker", ["compose", "down"], cwd, timeout_seconds=120)
