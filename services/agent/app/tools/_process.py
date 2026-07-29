from __future__ import annotations

import asyncio
from pathlib import Path

from ..policy import get_policy_engine
from .registry import ToolResult


async def run_argv(
    executable: str,
    arguments: list[str],
    cwd: Path,
    timeout_seconds: int = 60,
    max_output_chars: int = 4000,
) -> ToolResult:
    """Run executable + argv (never a shell string) and capture combined output."""
    try:
        process = await asyncio.create_subprocess_exec(
            executable,
            *arguments,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        return ToolResult(success=False, output=f"Executable not found: {executable}")

    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        process.kill()
        return ToolResult(success=False, output=f"Command timed out after {timeout_seconds}s.")

    output = (stdout + stderr).decode(errors="replace")[:max_output_chars]
    return ToolResult(success=(process.returncode == 0), output=output or f"Exit code {process.returncode}")


def resolve_cwd(path_str: str) -> tuple[Path | None, str | None]:
    """Validate a working directory exists and isn't policy-restricted."""
    cwd = Path(path_str).expanduser()
    if not cwd.exists() or not cwd.is_dir():
        return None, f"Directory not found: {cwd}"

    restricted = get_policy_engine().restricted_path_reason(cwd)
    if restricted:
        return None, restricted

    return cwd, None
