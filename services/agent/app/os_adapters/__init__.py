from __future__ import annotations

import sys

from .base import OperatingSystemAdapter

_adapter: OperatingSystemAdapter | None = None


def get_os_adapter() -> OperatingSystemAdapter:
    global _adapter
    if _adapter is None:
        if sys.platform == "win32":
            from .windows import WindowsAdapter

            _adapter = WindowsAdapter()
        else:
            from .linux import LinuxAdapter

            _adapter = LinuxAdapter()
    return _adapter


__all__ = ["OperatingSystemAdapter", "get_os_adapter"]
