import pytest

import app.browser.session as browser_session_module
from app.browser import get_browser_session
from app.tools.browser_tools import (
    ClickArgs,
    EmptyArgs,
    FillArgs,
    NavigateArgs,
    browser_click,
    browser_fill,
    browser_navigate,
    browser_read_page,
)


@pytest.fixture(autouse=True)
async def fresh_browser_session():
    # The browser session is a process-lifetime singleton by design (real
    # usage has one continuous event loop for the service's whole run), but
    # pytest-asyncio gives each test function its own event loop -- reusing
    # a Playwright connection across loops breaks it ("NoneType has no
    # attribute 'send'", hit for real on the second test in this file).
    # Force a fresh session per test instead.
    browser_session_module._session = None
    yield
    session = browser_session_module._session
    if session is not None and session._browser is not None:
        await session._browser.close()
        await session._playwright.stop()
    browser_session_module._session = None


async def test_navigate_and_read_page():
    nav_result = await browser_navigate(NavigateArgs(url="https://example.com"))
    assert nav_result.success
    assert "Example Domain" in nav_result.data["title"]

    read_result = await browser_read_page(EmptyArgs())
    assert read_result.success
    assert "Example Domain" in read_result.output


async def test_click_against_local_fixture_page():
    # A locally-set page rather than a real site, so the click target is
    # guaranteed stable -- unlike example.com's actual link text, which
    # includes an ellipsis character that a naive test would miss.
    session = get_browser_session()
    page = await session.get_page()
    await page.set_content(
        "<button onclick=\"document.getElementById('out').textContent='clicked'\">Go</button>"
        '<div id="out">not clicked</div>'
    )

    result = await browser_click(ClickArgs(role="button", text="Go"))

    assert result.success
    assert await page.locator("#out").inner_text() == "clicked"


async def test_fill_against_local_fixture_page():
    session = get_browser_session()
    page = await session.get_page()
    await page.set_content('<label>Name<input type="text" aria-label="Name" /></label>')

    result = await browser_fill(FillArgs(role="textbox", text="Name", value="EchoMind"))

    assert result.success
    assert result.data["confirmed_value"] == "EchoMind"


async def test_click_without_locator_hint_fails_cleanly():
    result = await browser_click(ClickArgs())
    assert not result.success
