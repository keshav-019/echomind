from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from ..policy import get_policy_engine
from ._process import resolve_cwd, run_argv
from .registry import ToolResult, tool

SEARCHABLE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs", ".c", ".h",
    ".cpp", ".hpp", ".cs", ".rb", ".php", ".json", ".yaml", ".yml", ".md",
}
SKIP_DIR_NAMES = {".git", "node_modules", ".venv", "venv", "dist", "build", "__pycache__", ".next", ".pytest_cache"}


class CodeSearchSymbolArgs(BaseModel):
    directory: str = Field(description="Directory to search under")
    symbol: str = Field(description="Symbol or text to search for")
    max_results: int = Field(default=50, ge=1, le=300)


@tool(
    name="code.search_symbol",
    description="Search source files under a directory for a symbol or text, returning matching file:line locations.",
    args_model=CodeSearchSymbolArgs,
)
async def code_search_symbol(args: CodeSearchSymbolArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.directory)
    if error:
        return ToolResult(success=False, output=error)

    pattern = re.compile(re.escape(args.symbol))
    matches: list[str] = []

    for path in cwd.rglob("*"):
        if len(matches) >= args.max_results:
            break
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        if not path.is_file() or path.suffix not in SEARCHABLE_EXTENSIONS:
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                matches.append(f"{path}:{lineno}: {line.strip()[:200]}")
                if len(matches) >= args.max_results:
                    break

    return ToolResult(success=True, output=f"Found {len(matches)} match(es).", data={"matches": matches})


class CodeOpenInEditorArgs(BaseModel):
    path: str = Field(description="File or directory to open in VS Code")


@tool(
    name="code.open_in_editor",
    description="Open a file or directory in VS Code (requires the 'code' CLI to be on PATH).",
    args_model=CodeOpenInEditorArgs,
)
async def code_open_in_editor(args: CodeOpenInEditorArgs) -> ToolResult:
    target = Path(args.path).expanduser()
    if not target.exists():
        return ToolResult(success=False, output=f"Path not found: {target}")

    restricted = get_policy_engine().restricted_path_reason(target)
    if restricted:
        return ToolResult(success=False, output=restricted)

    working_dir = target if target.is_dir() else target.parent
    return await run_argv("code", [str(target)], working_dir, timeout_seconds=15)
