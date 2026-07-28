from __future__ import annotations

import platform

import psutil
from pydantic import BaseModel

from .registry import ToolResult, tool


class SystemInfoArgs(BaseModel):
    pass


@tool(
    name="system.info",
    description="Report OS, CPU, and memory information for this machine.",
    args_model=SystemInfoArgs,
)
async def system_info(args: SystemInfoArgs) -> ToolResult:
    virtual_memory = psutil.virtual_memory()
    data = {
        "os": platform.system(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True),
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "memory_total_gb": round(virtual_memory.total / (1024**3), 2),
        "memory_used_percent": virtual_memory.percent,
    }
    summary = (
        f"{data['os']} {data['os_version']} ({data['architecture']}), "
        f"{data['cpu_count']} CPUs at {data['cpu_percent']}% load, "
        f"{data['memory_used_percent']}% of {data['memory_total_gb']}GB RAM used."
    )
    return ToolResult(success=True, output=summary, data=data)
