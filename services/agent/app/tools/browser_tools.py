from __future__ import annotations

from pydantic import BaseModel, Field

from ..browser import get_browser_session
from .registry import ToolResult, tool


class NavigateArgs(BaseModel):
    url: str = Field(description="URL to navigate to")


@tool(name="browser.navigate", description="Navigate the browser to a URL.", args_model=NavigateArgs)
async def browser_navigate(args: NavigateArgs) -> ToolResult:
    session = get_browser_session()
    try:
        page = await session.get_page()
        await page.goto(args.url, wait_until="domcontentloaded")
    except Exception as exc:
        return ToolResult(success=False, output=f"Navigation failed: {exc}")

    title = await page.title()
    return ToolResult(success=True, output=f"Loaded {page.url!r} ({title!r}).", data={"url": page.url, "title": title})


class EmptyArgs(BaseModel):
    pass


@tool(name="browser.read_page", description="Read the current page's title, URL, and visible text.", args_model=EmptyArgs)
async def browser_read_page(args: EmptyArgs) -> ToolResult:
    session = get_browser_session()
    page = await session.get_page()

    if page.url == "about:blank":
        return ToolResult(success=False, output="No page loaded yet -- call browser.navigate first.")

    title = await page.title()
    text = (await page.inner_text("body")).strip()[:4000]
    return ToolResult(success=True, output=text, data={"url": page.url, "title": title})


class LocatorArgs(BaseModel):
    role: str | None = Field(default=None, description="Accessible role, e.g. 'button', 'link', 'textbox'")
    text: str | None = Field(default=None, description="Visible text or accessible name to match")


def _resolve_locator(page, args: LocatorArgs):
    if args.role:
        return page.get_by_role(args.role, name=args.text) if args.text else page.get_by_role(args.role)
    if args.text:
        return page.get_by_text(args.text)
    return None


class ClickArgs(LocatorArgs):
    pass


@tool(
    name="browser.click",
    description="Click an element on the page by accessible role and/or visible text (never by coordinates).",
    args_model=ClickArgs,
)
async def browser_click(args: ClickArgs) -> ToolResult:
    session = get_browser_session()
    page = await session.get_page()

    locator = _resolve_locator(page, args)
    if locator is None:
        return ToolResult(success=False, output="Provide at least a role or text to identify the element.")

    try:
        await locator.first.click(timeout=5000)
    except Exception as exc:
        return ToolResult(success=False, output=f"Click failed: {exc}")

    return ToolResult(success=True, output="Clicked.", data={"url": page.url, "title": await page.title()})


class FillArgs(LocatorArgs):
    value: str = Field(description="Text to fill into the field")


@tool(
    name="browser.fill",
    description="Fill a form field identified by accessible role/text with a value. Reads the value back to confirm.",
    args_model=FillArgs,
)
async def browser_fill(args: FillArgs) -> ToolResult:
    session = get_browser_session()
    page = await session.get_page()

    locator = _resolve_locator(page, args)
    if locator is None:
        return ToolResult(success=False, output="Provide at least a role or text to identify the field.")

    try:
        await locator.first.fill(args.value, timeout=5000)
        confirmed = await locator.first.input_value()
    except Exception as exc:
        return ToolResult(success=False, output=f"Fill failed: {exc}")

    return ToolResult(success=True, output="Filled.", data={"confirmed_value": confirmed})
