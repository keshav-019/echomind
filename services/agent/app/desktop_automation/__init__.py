from __future__ import annotations

import sys
from typing import Protocol

from ..result import ToolResult


class DesktopAutomation(Protocol):
    """UI-automation actions against real desktop windows -- element-based,
    never coordinate-based, per the roadmap's explicit guidance."""

    async def read_accessibility_tree(self, window_title: str, max_elements: int = 200) -> ToolResult: ...

    async def click_element(self, window_title: str, element: str) -> ToolResult: ...

    async def enter_text(self, window_title: str, element: str, text: str) -> ToolResult: ...

    async def send_shortcut(self, window_title: str, shortcut: str) -> ToolResult: ...


_automation: DesktopAutomation | None = None
_checked = False


def get_desktop_automation() -> DesktopAutomation | None:
    """Returns the Windows implementation, or None on platforms without one yet
    (Linux would need AT-SPI/pyatspi -- deferred, see Phase 5 plan notes)."""
    global _automation, _checked
    if not _checked:
        _checked = True
        if sys.platform == "win32":
            from .windows import WindowsDesktopAutomation

            _automation = WindowsDesktopAutomation()
    return _automation
