from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

from ..policy import get_policy_engine
from .registry import ToolResult


async def run_argv(
    executable: str,
    arguments: list[str],
    cwd: Path,
    timeout_seconds: int = 60,
    max_output_chars: int = 4000,
    extra_env: dict[str, str] | None = None,
    input_text: str | None = None,
) -> ToolResult:
    """Run executable + argv (never a shell string) and capture combined output.

    extra_env merges into the child's environment -- the safe way to pass
    user-controlled text into a PowerShell -Command script (via $env:NAME)
    without string-interpolating it into the command itself.
    input_text, if given, is written to stdin and closed (e.g. piping text
    into `xclip` for a clipboard write).
    """
    env = {**os.environ, **extra_env} if extra_env else None

    # On Windows, tools like npm/pip are actually npm.cmd/pip.exe-adjacent
    # .cmd shims; CreateProcess (what create_subprocess_exec uses without a
    # shell) won't resolve the .cmd extension the way a shell would, so a
    # bare "npm" raises FileNotFoundError even though npm is on PATH.
    # shutil.which() does the same PATHEXT-aware resolution a shell would,
    # without needing shell=True. Confirmed live: "npm" alone fails to spawn
    # at all on this machine; shutil.which("npm") correctly finds npm.CMD.
    resolved_executable = shutil.which(executable) or executable

    try:
        process = await asyncio.create_subprocess_exec(
            resolved_executable,
            *arguments,
            cwd=str(cwd),
            env=env,
            stdin=asyncio.subprocess.PIPE if input_text is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        return ToolResult(success=False, output=f"Executable not found: {executable}")

    stdin_bytes = input_text.encode() if input_text is not None else None

    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(input=stdin_bytes), timeout=timeout_seconds)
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
