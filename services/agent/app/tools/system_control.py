from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from ..os_adapters import get_os_adapter
from ..policy import get_policy_engine
from .registry import ToolResult, tool


class EmptyArgs(BaseModel):
    pass


@tool(name="system.get_volume", description="Get the current system output volume as a percentage.", args_model=EmptyArgs)
async def system_get_volume(args: EmptyArgs) -> ToolResult:
    return await get_os_adapter().get_volume()


class SetVolumeArgs(BaseModel):
    percentage: int = Field(ge=0, le=100, description="Target volume, 0-100")


@tool(name="system.set_volume", description="Set the system output volume.", args_model=SetVolumeArgs)
async def system_set_volume(args: SetVolumeArgs) -> ToolResult:
    return await get_os_adapter().set_volume(args.percentage)


@tool(name="clipboard.read", description="Read the current text clipboard contents.", args_model=EmptyArgs)
async def clipboard_read(args: EmptyArgs) -> ToolResult:
    return await get_os_adapter().read_clipboard()


class ClipboardWriteArgs(BaseModel):
    text: str = Field(description="Text to copy to the clipboard")


@tool(name="clipboard.write", description="Replace the clipboard contents with the given text.", args_model=ClipboardWriteArgs)
async def clipboard_write(args: ClipboardWriteArgs) -> ToolResult:
    return await get_os_adapter().write_clipboard(args.text)


class NotifyArgs(BaseModel):
    title: str = Field(description="Notification title")
    message: str = Field(description="Notification body")


@tool(
    name="system.notify",
    description="Show a desktop notification. Best-effort: some desktop environments may suppress it.",
    args_model=NotifyArgs,
)
async def system_notify(args: NotifyArgs) -> ToolResult:
    return await get_os_adapter().notify(args.title, args.message)


class ScreenshotArgs(BaseModel):
    output_path: str = Field(description="File path (e.g. ending in .png) to save the screenshot to")


@tool(name="system.screenshot", description="Capture the screen and save it to a file.", args_model=ScreenshotArgs)
async def system_screenshot(args: ScreenshotArgs) -> ToolResult:
    output_path = Path(args.output_path).expanduser()

    restricted = get_policy_engine().restricted_path_reason(output_path.parent)
    if restricted:
        return ToolResult(success=False, output=restricted)

    if not output_path.parent.exists():
        return ToolResult(success=False, output=f"Directory does not exist: {output_path.parent}")

    return await get_os_adapter().screenshot(output_path)


@tool(name="system.list_wifi_networks", description="List nearby Wi-Fi networks.", args_model=EmptyArgs)
async def system_list_wifi_networks(args: EmptyArgs) -> ToolResult:
    return await get_os_adapter().list_wifi_networks()
