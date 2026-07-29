from __future__ import annotations

from pydantic import BaseModel, Field

from ._process import resolve_cwd, run_argv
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
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    return await run_argv(args.executable, args.arguments, cwd, timeout_seconds=args.timeout_seconds)
