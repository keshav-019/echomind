from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolResult:
    """Outcome of a tool call. Lives outside app.tools so app.os_adapters (which
    tools delegate to) can use it without importing back into app.tools and
    creating a circular dependency."""

    success: bool
    output: str
    data: dict[str, Any] | None = None
