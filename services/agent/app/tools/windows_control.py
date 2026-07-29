from __future__ import annotations

from pydantic import BaseModel, Field

from ..os_adapters import get_os_adapter
from .registry import ToolResult, tool


class EmptyArgs(BaseModel):
    pass


@tool(
    name="application.list_windows",
    description="List open application windows with a visible title.",
    args_model=EmptyArgs,
)
async def application_list_windows(args: EmptyArgs) -> ToolResult:
    return await get_os_adapter().list_windows()


class WindowTitleArgs(BaseModel):
    title: str = Field(description="Window title, or a substring of it")


@tool(
    name="application.focus_window",
    description="Bring a window matching the given title to the foreground.",
    args_model=WindowTitleArgs,
)
async def application_focus_window(args: WindowTitleArgs) -> ToolResult:
    return await get_os_adapter().focus_window(args.title)


@tool(
    name="application.close_window",
    description="Close (terminate) the application whose window matches the given title. Unsaved work in it will be lost.",
    args_model=WindowTitleArgs,
    reversible=False,
)
async def application_close_window(args: WindowTitleArgs) -> ToolResult:
    return await get_os_adapter().close_window(args.title)
