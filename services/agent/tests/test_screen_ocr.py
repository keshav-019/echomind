import sys

import pytest

from app.tools.desktop_automation_tools import ReadScreenTextArgs, system_read_screen_text

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="screen OCR is Windows-only so far")


async def test_read_screen_text_finds_real_text():
    # This machine always has visible text on screen (a taskbar, an editor,
    # a terminal, ...) -- confirmed manually before writing this test.
    result = await system_read_screen_text(ReadScreenTextArgs())

    assert result.success
    assert len(result.data["text"]) > 0
