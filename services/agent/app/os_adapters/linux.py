from __future__ import annotations

import re
from pathlib import Path

from ..result import ToolResult
from ..tools._process import run_argv

_NEUTRAL_CWD = Path.home()
_VOLUME_PATTERN = re.compile(r"(\d+)%")


class LinuxAdapter:
    async def get_volume(self) -> ToolResult:
        result = await run_argv("pactl", ["get-sink-volume", "@DEFAULT_SINK@"], _NEUTRAL_CWD, timeout_seconds=10)
        if not result.success:
            return result

        match = _VOLUME_PATTERN.search(result.output)
        if not match:
            return ToolResult(success=False, output=f"Could not parse volume from: {result.output}")

        percentage = int(match.group(1))
        return ToolResult(success=True, output=f"Volume is {percentage}%.", data={"percentage": percentage})

    async def set_volume(self, percentage: int) -> ToolResult:
        clamped = max(0, min(100, percentage))
        result = await run_argv(
            "pactl", ["set-sink-volume", "@DEFAULT_SINK@", f"{clamped}%"], _NEUTRAL_CWD, timeout_seconds=10
        )
        if not result.success:
            return result
        return ToolResult(success=True, output=f"Volume set to {clamped}%.", data={"percentage": clamped})

    async def read_clipboard(self) -> ToolResult:
        result = await run_argv("xclip", ["-selection", "clipboard", "-o"], _NEUTRAL_CWD, timeout_seconds=10)
        if result.success:
            return result
        return await run_argv("wl-paste", [], _NEUTRAL_CWD, timeout_seconds=10)

    async def write_clipboard(self, text: str) -> ToolResult:
        result = await run_argv(
            "xclip", ["-selection", "clipboard"], _NEUTRAL_CWD, timeout_seconds=10, input_text=text
        )
        if result.success:
            return ToolResult(success=True, output="Clipboard updated.")

        result = await run_argv("wl-copy", [], _NEUTRAL_CWD, timeout_seconds=10, input_text=text)
        if result.success:
            return ToolResult(success=True, output="Clipboard updated.")

        return ToolResult(success=False, output="Could not set clipboard: neither xclip nor wl-copy is available.")

    async def notify(self, title: str, message: str) -> ToolResult:
        result = await run_argv("notify-send", [title, message], _NEUTRAL_CWD, timeout_seconds=10)
        if result.success:
            return ToolResult(success=True, output="Notification sent.")
        return result

    async def list_windows(self) -> ToolResult:
        result = await run_argv("wmctrl", ["-l"], _NEUTRAL_CWD, timeout_seconds=10)
        if not result.success:
            return result

        windows = []
        for line in result.output.splitlines():
            parts = line.split(None, 3)
            if len(parts) == 4:
                windows.append({"id": parts[0], "desktop": parts[1], "host": parts[2], "title": parts[3]})

        return ToolResult(success=True, output=f"{len(windows)} window(s).", data={"windows": windows})

    async def focus_window(self, title: str) -> ToolResult:
        result = await run_argv("wmctrl", ["-a", title], _NEUTRAL_CWD, timeout_seconds=10)
        if result.success:
            return ToolResult(success=True, output=f"Focused window matching {title!r}.")
        return ToolResult(success=False, output=f"No window found matching {title!r}.")

    async def close_window(self, title: str) -> ToolResult:
        result = await run_argv("wmctrl", ["-c", title], _NEUTRAL_CWD, timeout_seconds=10)
        if result.success:
            return ToolResult(success=True, output=f"Closed window matching {title!r}.")
        return ToolResult(success=False, output=f"No window found matching {title!r}.")

    async def screenshot(self, output_path: Path) -> ToolResult:
        try:
            from PIL import ImageGrab

            image = ImageGrab.grab()
            image.save(str(output_path))
        except Exception as exc:
            return ToolResult(
                success=False,
                output=f"Screenshot failed: {exc}. On Linux this needs 'scrot' installed.",
            )
        return ToolResult(success=True, output=f"Screenshot saved to {output_path}.", data={"path": str(output_path)})

    async def list_wifi_networks(self) -> ToolResult:
        return await run_argv("nmcli", ["device", "wifi", "list"], _NEUTRAL_CWD, timeout_seconds=20)
