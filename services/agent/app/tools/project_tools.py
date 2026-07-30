from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from ._process import resolve_cwd, run_argv
from .registry import ToolResult, tool

# Keeps references to detached "start" processes alive so asyncio doesn't warn
# about a garbage-collected subprocess transport while it's still running.
_background_processes: list[asyncio.subprocess.Process] = []


@dataclass(frozen=True)
class ProjectInfo:
    type: str
    evidence: list[str]
    install_command: list[str] | None
    test_command: list[str] | None
    build_command: list[str] | None
    start_command: list[str] | None


def _detect_project(cwd: Path) -> ProjectInfo:
    def exists(name: str) -> bool:
        return (cwd / name).exists()

    if exists("package.json"):
        return ProjectInfo(
            type="node",
            evidence=["package.json"],
            install_command=["npm", "install"],
            test_command=["npm", "test"],
            build_command=["npm", "run", "build"],
            start_command=["npm", "start"],
        )

    if exists("requirements.txt") or exists("pyproject.toml"):
        evidence = [name for name in ("requirements.txt", "pyproject.toml") if exists(name)]
        install_command = ["pip", "install", "-r", "requirements.txt"] if exists("requirements.txt") else ["pip", "install", "-e", "."]
        return ProjectInfo(
            type="python",
            evidence=evidence,
            install_command=install_command,
            test_command=["pytest"],
            build_command=None,
            start_command=None,
        )

    if exists("pom.xml"):
        return ProjectInfo(
            type="java-maven",
            evidence=["pom.xml"],
            install_command=["mvn", "install"],
            test_command=["mvn", "test"],
            build_command=["mvn", "package"],
            start_command=None,
        )

    if exists("build.gradle") or exists("build.gradle.kts"):
        evidence = [name for name in ("build.gradle", "build.gradle.kts") if exists(name)]
        return ProjectInfo(
            type="java-gradle",
            evidence=evidence,
            install_command=["gradle", "build"],
            test_command=["gradle", "test"],
            build_command=["gradle", "build"],
            start_command=None,
        )

    if exists("Cargo.toml"):
        return ProjectInfo(
            type="rust",
            evidence=["Cargo.toml"],
            install_command=["cargo", "fetch"],
            test_command=["cargo", "test"],
            build_command=["cargo", "build"],
            start_command=["cargo", "run"],
        )

    if exists("go.mod"):
        return ProjectInfo(
            type="go",
            evidence=["go.mod"],
            install_command=["go", "mod", "download"],
            test_command=["go", "test", "./..."],
            build_command=["go", "build", "./..."],
            start_command=["go", "run", "."],
        )

    return ProjectInfo(type="unknown", evidence=[], install_command=None, test_command=None, build_command=None, start_command=None)


class ProjectDetectArgs(BaseModel):
    working_directory: str = Field(description="Project root to inspect")


@tool(
    name="project.detect",
    description="Detect a project's stack (node/python/java/rust/go) and its suggested install/test/build/start commands.",
    args_model=ProjectDetectArgs,
)
async def project_detect(args: ProjectDetectArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    info = _detect_project(cwd)
    if info.type == "unknown":
        return ToolResult(success=True, output="Could not detect a known project type in this directory.", data={"type": "unknown"})

    summary = (
        f"Detected {info.type} project (evidence: {', '.join(info.evidence)}). "
        f"install={info.install_command}, test={info.test_command}, "
        f"build={info.build_command}, start={info.start_command}"
    )
    return ToolResult(
        success=True,
        output=summary,
        data={
            "type": info.type,
            "evidence": info.evidence,
            "install_command": info.install_command,
            "test_command": info.test_command,
            "build_command": info.build_command,
            "start_command": info.start_command,
        },
    )


class ProjectCommandArgs(BaseModel):
    working_directory: str = Field(description="Project root to run the command in")
    command_override: list[str] | None = Field(
        default=None, description="Executable + arguments to use instead of the auto-detected default"
    )
    timeout_seconds: int = Field(default=300, ge=1, le=1800)


async def _run_detected_command(args: ProjectCommandArgs, command_kind: str) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    command = args.command_override
    if not command:
        info = _detect_project(cwd)
        command = getattr(info, f"{command_kind}_command")
        if not command:
            return ToolResult(
                success=False,
                output=f"No default {command_kind} command detected for this project ({info.type}). Provide command_override.",
            )

    executable, *arguments = command
    return await run_argv(executable, arguments, cwd, timeout_seconds=args.timeout_seconds)


@tool(
    name="project.install_dependencies",
    description="Install a project's dependencies using its detected package manager (or command_override).",
    args_model=ProjectCommandArgs,
)
async def project_install_dependencies(args: ProjectCommandArgs) -> ToolResult:
    return await _run_detected_command(args, "install")


@tool(
    name="project.run_tests",
    description="Run a project's test suite using its detected test command (or command_override).",
    args_model=ProjectCommandArgs,
)
async def project_run_tests(args: ProjectCommandArgs) -> ToolResult:
    return await _run_detected_command(args, "test")


@tool(
    name="project.build",
    description="Build a project using its detected build command (or command_override).",
    args_model=ProjectCommandArgs,
)
async def project_build(args: ProjectCommandArgs) -> ToolResult:
    return await _run_detected_command(args, "build")


@tool(
    name="project.start",
    description=(
        "Start a project's dev server/process using its detected start command (or "
        "command_override). Launches it in the background and returns immediately "
        "instead of waiting for it to exit."
    ),
    args_model=ProjectCommandArgs,
    reversible=False,
)
async def project_start(args: ProjectCommandArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    command = args.command_override
    if not command:
        info = _detect_project(cwd)
        command = info.start_command
        if not command:
            return ToolResult(
                success=False,
                output=f"No default start command detected for this project ({info.type}). Provide command_override.",
            )

    executable, *arguments = command
    # See _process.py's run_argv for why: on Windows, npm/etc. are .cmd
    # shims that a shell-less CreateProcess can't resolve from the bare
    # name alone, even though the executable is genuinely on PATH.
    resolved_executable = shutil.which(executable) or executable
    try:
        process = await asyncio.create_subprocess_exec(
            resolved_executable,
            *arguments,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        return ToolResult(success=False, output=f"Executable not found: {executable}")

    # Give it a moment to fail fast (missing deps, port in use) before declaring success,
    # rather than blocking for the full timeout on what's usually a long-running process.
    await asyncio.sleep(1.5)

    if process.returncode is not None:
        stdout, stderr = await process.communicate()
        output = (stdout + stderr).decode(errors="replace")[:4000]
        if process.returncode != 0:
            return ToolResult(success=False, output=output or f"Process exited immediately with code {process.returncode}")
        return ToolResult(success=True, output=output or "Process completed immediately.", data={"pid": process.pid, "exit_code": 0})

    _background_processes.append(process)
    return ToolResult(
        success=True,
        output=f"Started '{' '.join(command)}' in {cwd} (pid {process.pid}). It will keep running in the background.",
        data={"pid": process.pid},
    )
