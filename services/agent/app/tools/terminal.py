from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel, Field

from ..policy import get_policy_engine
from .registry import ToolResult, tool


class TerminalRunArgs(BaseModel):
    executable: str = Field(description="Executable to run, e.g. 'git' or 'npm' (no shell string)")
    arguments: list[str] = Field(default_factory=list, description="Argument list passed directly to the executable")
    working_directory: str = Field(description="Absolute directory to run the command in")
    timeout_seconds: int = Field(default=60, ge=1, le=300)


@tool(
    name="terminal.run",
    description="Run a command as an executable plus argument list. No shell interpretation is performed.",
    args_model=TerminalRunArgs,
    reversible=False,
)
async def terminal_run(args: TerminalRunArgs) -> ToolResult:
    cwd = Path(args.working_directory).expanduser()
    if not cwd.exists() or not cwd.is_dir():
        return ToolResult(success=False, output=f"Working directory not found: {cwd}")

    restricted = get_policy_engine().restricted_path_reason(cwd)
    if restricted:
        return ToolResult(success=False, output=restricted)

    try:
        process = await asyncio.create_subprocess_exec(
            args.executable,
            *args.arguments,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=args.timeout_seconds)
        except asyncio.TimeoutError:
            process.kill()
            return ToolResult(success=False, output=f"Command timed out after {args.timeout_seconds}s.")
    except FileNotFoundError:
        return ToolResult(success=False, output=f"Executable not found: {args.executable}")

    output = (stdout + stderr).decode(errors="replace")[:4000]
    return ToolResult(success=(process.returncode == 0), output=output or f"Exit code {process.returncode}")
