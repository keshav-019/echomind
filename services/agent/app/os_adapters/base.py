from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..result import ToolResult


class OperatingSystemAdapter(Protocol):
    """OS-specific implementations of system control actions.

    Tool handlers in app/tools/system_control.py and windows_control.py stay
    OS-agnostic by delegating here; all sys.platform branching lives in
    windows.py and linux.py instead of being scattered across tool files.
    """

    async def get_volume(self) -> ToolResult: ...

    async def set_volume(self, percentage: int) -> ToolResult: ...

    async def read_clipboard(self) -> ToolResult: ...

    async def write_clipboard(self, text: str) -> ToolResult: ...

    async def notify(self, title: str, message: str) -> ToolResult: ...

    async def list_windows(self) -> ToolResult: ...

    async def focus_window(self, title: str) -> ToolResult: ...

    async def close_window(self, title: str) -> ToolResult: ...

    async def screenshot(self, output_path: Path) -> ToolResult: ...

    async def list_wifi_networks(self) -> ToolResult: ...
