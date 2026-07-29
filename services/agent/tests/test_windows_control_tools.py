from app.tools.windows_control import (
    EmptyArgs,
    WindowTitleArgs,
    application_close_window,
    application_focus_window,
    application_list_windows,
)


async def test_list_windows_returns_success():
    result = await application_list_windows(EmptyArgs())
    assert result.success


async def test_focus_missing_window_fails_cleanly():
    result = await application_focus_window(WindowTitleArgs(title="definitely-not-a-real-window-title-xyz"))
    assert not result.success


async def test_close_missing_window_fails_cleanly():
    # Never exercised against a real title here -- that would kill a real process.
    result = await application_close_window(WindowTitleArgs(title="definitely-not-a-real-window-title-xyz"))
    assert not result.success
