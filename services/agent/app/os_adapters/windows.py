from __future__ import annotations

import json
from pathlib import Path

from ..result import ToolResult
from ..tools._process import run_argv

_NEUTRAL_CWD = Path.home()


def _volume_endpoint():
    # Imported lazily: pycaw/comtypes are Windows-only and this module should
    # still be importable (just unused) if something ever imports it elsewhere.
    from pycaw.pycaw import AudioUtilities

    return AudioUtilities.GetSpeakers().EndpointVolume


class WindowsAdapter:
    async def get_volume(self) -> ToolResult:
        try:
            scalar = _volume_endpoint().GetMasterVolumeLevelScalar()
        except Exception as exc:
            return ToolResult(success=False, output=f"Could not read volume: {exc}")
        percentage = round(scalar * 100)
        return ToolResult(success=True, output=f"Volume is {percentage}%.", data={"percentage": percentage})

    async def set_volume(self, percentage: int) -> ToolResult:
        clamped = max(0, min(100, percentage))
        try:
            _volume_endpoint().SetMasterVolumeLevelScalar(clamped / 100.0, None)
        except Exception as exc:
            return ToolResult(success=False, output=f"Could not set volume: {exc}")
        return ToolResult(success=True, output=f"Volume set to {clamped}%.", data={"percentage": clamped})

    async def read_clipboard(self) -> ToolResult:
        return await run_argv("powershell", ["-NoProfile", "-Command", "Get-Clipboard"], _NEUTRAL_CWD, timeout_seconds=15)

    async def write_clipboard(self, text: str) -> ToolResult:
        result = await run_argv(
            "powershell",
            ["-NoProfile", "-Command", "$input | Set-Clipboard"],
            _NEUTRAL_CWD,
            timeout_seconds=15,
            input_text=text,
        )
        if result.success:
            return ToolResult(success=True, output="Clipboard updated.")
        return result

    async def notify(self, title: str, message: str) -> ToolResult:
        script = (
            "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
            "$notify = New-Object System.Windows.Forms.NotifyIcon; "
            "$notify.Icon = [System.Drawing.SystemIcons]::Information; "
            "$notify.Visible = $true; "
            "$notify.ShowBalloonTip(5000, $env:ECHOMIND_TITLE, $env:ECHOMIND_MESSAGE, "
            "[System.Windows.Forms.ToolTipIcon]::Info); "
            "Start-Sleep -Seconds 1; "
            "$notify.Dispose()"
        )
        result = await run_argv(
            "powershell",
            ["-NoProfile", "-Command", script],
            _NEUTRAL_CWD,
            timeout_seconds=15,
            extra_env={"ECHOMIND_TITLE": title, "ECHOMIND_MESSAGE": message},
        )
        if result.success:
            return ToolResult(success=True, output="Notification sent.")
        return result

    async def list_windows(self) -> ToolResult:
        script = (
            "@(Get-Process | Where-Object { $_.MainWindowTitle } | "
            "Select-Object Id,ProcessName,MainWindowTitle) | ConvertTo-Json -Compress"
        )
        result = await run_argv("powershell", ["-NoProfile", "-Command", script], _NEUTRAL_CWD, timeout_seconds=15)
        if not result.success:
            return result

        try:
            windows = json.loads(result.output or "[]")
        except json.JSONDecodeError:
            return ToolResult(success=True, output=result.output)

        return ToolResult(success=True, output=f"{len(windows)} window(s) with a title.", data={"windows": windows})

    async def focus_window(self, title: str) -> ToolResult:
        script = "(New-Object -ComObject WScript.Shell).AppActivate($env:ECHOMIND_TITLE)"
        result = await run_argv(
            "powershell",
            ["-NoProfile", "-Command", script],
            _NEUTRAL_CWD,
            timeout_seconds=15,
            extra_env={"ECHOMIND_TITLE": title},
        )
        if result.success and "True" in result.output:
            return ToolResult(success=True, output=f"Focused window matching {title!r}.")
        return ToolResult(success=False, output=f"No window found matching {title!r}.")

    async def close_window(self, title: str) -> ToolResult:
        script = (
            "$proc = Get-Process | Where-Object { $_.MainWindowTitle -eq $env:ECHOMIND_TITLE } | "
            "Select-Object -First 1; "
            'if ($proc) { Stop-Process -Id $proc.Id -Force; Write-Output "closed:$($proc.Id)" } '
            'else { Write-Output "not_found" }'
        )
        result = await run_argv(
            "powershell",
            ["-NoProfile", "-Command", script],
            _NEUTRAL_CWD,
            timeout_seconds=15,
            extra_env={"ECHOMIND_TITLE": title},
        )
        if result.success and result.output.strip().startswith("closed:"):
            return ToolResult(success=True, output=f"Closed window matching {title!r}.")
        return ToolResult(success=False, output=f"No window found matching {title!r}.")

    async def screenshot(self, output_path: Path) -> ToolResult:
        try:
            from PIL import ImageGrab

            image = ImageGrab.grab()
            image.save(str(output_path))
        except Exception as exc:
            return ToolResult(success=False, output=f"Screenshot failed: {exc}")
        return ToolResult(success=True, output=f"Screenshot saved to {output_path}.", data={"path": str(output_path)})

    async def list_wifi_networks(self) -> ToolResult:
        return await run_argv("netsh", ["wlan", "show", "networks"], _NEUTRAL_CWD, timeout_seconds=20)
