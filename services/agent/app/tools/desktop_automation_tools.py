from __future__ import annotations

import asyncio
import sys

from pydantic import BaseModel, Field

from ..desktop_automation import get_desktop_automation
from .registry import ToolResult, tool


def _unsupported_os() -> ToolResult:
    return ToolResult(
        success=False,
        output=f"Desktop UI automation is not implemented on {sys.platform} yet (Windows only so far).",
    )


class ReadAccessibilityTreeArgs(BaseModel):
    window_title: str = Field(description="Window title (exact match preferred; falls back to a unique substring)")
    max_elements: int = Field(default=200, ge=1, le=1000)


@tool(
    name="application.read_accessibility_tree",
    description="Read the named/interactive UI elements of a window via its accessibility tree. Prefer this over OCR.",
    args_model=ReadAccessibilityTreeArgs,
)
async def application_read_accessibility_tree(args: ReadAccessibilityTreeArgs) -> ToolResult:
    automation = get_desktop_automation()
    if automation is None:
        return _unsupported_os()
    return await automation.read_accessibility_tree(args.window_title, args.max_elements)


class ClickElementArgs(BaseModel):
    window_title: str = Field(description="Window title (exact match preferred)")
    element: str = Field(description="Element name or automation ID to click, from read_accessibility_tree")


@tool(
    name="application.click_element",
    description="Click a UI element by name/automation ID (never by screen coordinates).",
    args_model=ClickElementArgs,
)
async def application_click_element(args: ClickElementArgs) -> ToolResult:
    automation = get_desktop_automation()
    if automation is None:
        return _unsupported_os()
    return await automation.click_element(args.window_title, args.element)


class EnterTextArgs(BaseModel):
    window_title: str = Field(description="Window title (exact match preferred)")
    element: str = Field(description="Element name or automation ID to type into")
    text: str = Field(description="Text to enter")


@tool(
    name="application.enter_text",
    description="Enter text into a UI element by name/automation ID. Reads the value back to confirm it landed.",
    args_model=EnterTextArgs,
)
async def application_enter_text(args: EnterTextArgs) -> ToolResult:
    automation = get_desktop_automation()
    if automation is None:
        return _unsupported_os()
    return await automation.enter_text(args.window_title, args.element, args.text)


class SendShortcutArgs(BaseModel):
    window_title: str = Field(description="Window title to focus before sending the shortcut")
    shortcut: str = Field(description="Shortcut like 'Ctrl+S' or 'Ctrl+Shift+Escape'")


@tool(
    name="application.send_shortcut",
    description="Focus a window and send it a keyboard shortcut (e.g. 'Ctrl+S').",
    args_model=SendShortcutArgs,
)
async def application_send_shortcut(args: SendShortcutArgs) -> ToolResult:
    automation = get_desktop_automation()
    if automation is None:
        return _unsupported_os()
    return await automation.send_shortcut(args.window_title, args.shortcut)


class ReadScreenTextArgs(BaseModel):
    pass


@tool(
    name="system.read_screen_text",
    description=(
        "OCR the current screen and return recognized text. Fallback only -- prefer "
        "application.read_accessibility_tree when the app exposes proper accessibility info."
    ),
    args_model=ReadScreenTextArgs,
)
async def system_read_screen_text(args: ReadScreenTextArgs) -> ToolResult:
    if sys.platform != "win32":
        return ToolResult(success=False, output="Screen OCR is only implemented on Windows so far.")

    try:
        import winocr
        from PIL import ImageGrab

        image = ImageGrab.grab()
        result = await asyncio.to_thread(winocr.recognize_pil_sync, image, lang="en")
    except Exception as exc:
        return ToolResult(success=False, output=f"OCR failed: {exc}")

    text = result["text"].strip()
    if not text:
        return ToolResult(success=True, output="No text detected on screen.", data={"text": ""})

    return ToolResult(success=True, output=text[:4000], data={"text": text})
