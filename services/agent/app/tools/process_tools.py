from __future__ import annotations

import psutil
from pydantic import BaseModel, Field

from .registry import ToolResult, tool


class ProcessListArgs(BaseModel):
    name_filter: str | None = Field(default=None, description="Only include processes whose name contains this substring")
    limit: int = Field(default=50, ge=1, le=500)


@tool(
    name="process.list",
    description="List running processes with pid, name, and memory usage.",
    args_model=ProcessListArgs,
)
async def process_list(args: ProcessListArgs) -> ToolResult:
    processes: list[dict[str, object]] = []

    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        try:
            info = proc.info
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

        name = info.get("name") or ""
        if args.name_filter and args.name_filter.lower() not in name.lower():
            continue

        memory = info.get("memory_info")
        processes.append(
            {
                "pid": info.get("pid"),
                "name": name,
                "memory_mb": round(memory.rss / (1024 * 1024), 1) if memory else None,
            }
        )
        if len(processes) >= args.limit:
            break

    return ToolResult(success=True, output=f"{len(processes)} process(es).", data={"processes": processes})
