from __future__ import annotations

import asyncio
import sys

from pydantic import BaseModel, Field

from .registry import ToolResult, tool


class ApplicationOpenArgs(BaseModel):
    application: str = Field(description="Application name or path to launch")


@tool(
    name="application.open",
    description="Launch an application by name or path.",
    args_model=ApplicationOpenArgs,
)
async def application_open(args: ApplicationOpenArgs) -> ToolResult:
    app_name = args.application.strip()
    if not app_name:
        return ToolResult(success=False, output="No application specified.")

    if sys.platform == "win32":
        executable, cmd_args = "cmd", ["/c", "start", "", app_name]
    elif sys.platform == "darwin":
        executable, cmd_args = "open", ["-a", app_name]
    else:
        executable, cmd_args = "xdg-open", [app_name]

    try:
        process = await asyncio.create_subprocess_exec(
            executable,
            *cmd_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=15)
    except (OSError, asyncio.TimeoutError) as exc:
        return ToolResult(success=False, output=f"Failed to launch {app_name}: {exc}")

    if process.returncode != 0:
        message = stderr.decode(errors="replace") or f"Launch failed with exit code {process.returncode}."
        return ToolResult(success=False, output=message)

    return ToolResult(success=True, output=f"Launched {app_name}.")
