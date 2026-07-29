from __future__ import annotations

from playwright.async_api import Browser, Page, Playwright, async_playwright


class BrowserSession:
    """A single lazily-launched, process-lifetime browser page.

    Reused across chat turns (and tool calls) so navigation state persists --
    reasonable for a personal single-user assistant, same lazy-singleton
    pattern as the STT/TTS/OS-adapter modules."""

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._page: Page | None = None

    async def get_page(self) -> Page:
        if self._page is None:
            self._playwright = await async_playwright().start()
            try:
                self._browser = await self._playwright.chromium.launch(headless=True)
            except Exception as exc:
                await self._playwright.stop()
                self._playwright = None
                raise RuntimeError(
                    "Could not launch the browser. Run 'playwright install chromium' in services/agent first."
                ) from exc
            self._page = await self._browser.new_page()
        return self._page


_session: BrowserSession | None = None


def get_browser_session() -> BrowserSession:
    global _session
    if _session is None:
        _session = BrowserSession()
    return _session
