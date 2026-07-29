from __future__ import annotations

import fnmatch
from pathlib import Path

from pydantic import BaseModel, Field

from ..policy import get_policy_engine
from .registry import ToolResult, tool


class FilesystemSearchArgs(BaseModel):
    directory: str = Field(description="Directory to search in")
    pattern: str = Field(default="*", description="Glob pattern to match against file names, e.g. '*.py'")
    max_results: int = Field(default=50, ge=1, le=500)


@tool(
    name="filesystem.search",
    description="Search for files under a directory matching a glob pattern.",
    args_model=FilesystemSearchArgs,
)
async def filesystem_search(args: FilesystemSearchArgs) -> ToolResult:
    root = Path(args.directory).expanduser()
    if not root.exists() or not root.is_dir():
        return ToolResult(success=False, output=f"Directory not found: {root}")

    restricted = get_policy_engine().restricted_path_reason(root)
    if restricted:
        return ToolResult(success=False, output=restricted)

    matches: list[str] = []
    for path in root.rglob("*"):
        if len(matches) >= args.max_results:
            break
        if path.is_file() and fnmatch.fnmatch(path.name, args.pattern):
            matches.append(str(path))

    return ToolResult(success=True, output=f"Found {len(matches)} file(s).", data={"matches": matches})


class FilesystemReadArgs(BaseModel):
    path: str = Field(description="File to read")
    max_bytes: int = Field(default=20000, ge=1, le=200000)


@tool(
    name="filesystem.read",
    description="Read the text content of a file.",
    args_model=FilesystemReadArgs,
)
async def filesystem_read(args: FilesystemReadArgs) -> ToolResult:
    target = Path(args.path).expanduser()
    if not target.exists() or not target.is_file():
        return ToolResult(success=False, output=f"File not found: {target}")

    restricted = get_policy_engine().restricted_path_reason(target)
    if restricted:
        return ToolResult(success=False, output=restricted)

    try:
        content = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return ToolResult(success=False, output=f"Could not read file: {exc}")

    truncated = content[: args.max_bytes]
    suffix = "\n...[truncated]" if len(content) > args.max_bytes else ""
    return ToolResult(
        success=True,
        output=truncated + suffix,
        data={"path": str(target), "bytes": len(content)},
    )
