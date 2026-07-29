import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from app.tools.desktop_automation_tools import (
    ClickElementArgs,
    EnterTextArgs,
    ReadAccessibilityTreeArgs,
    SendShortcutArgs,
    application_click_element,
    application_enter_text,
    application_read_accessibility_tree,
    application_send_shortcut,
)

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="desktop UI automation is Windows-only so far")

FIXTURE_SCRIPT = Path(__file__).parent / "fixtures" / "automation_target.ps1"


@pytest.fixture
def automation_target():
    # A WinForms window with a unique title, so the test can never collide
    # with (or accidentally act on) a real window the user has open --
    # WinForms was chosen after Tk was tried first and turned out not to
    # expose its widgets to UI Automation at all (only window chrome showed
    # up in the tree).
    title = f"EchoMind Test {uuid.uuid4().hex[:8]}"
    process = subprocess.Popen(["powershell", "-NoProfile", "-File", str(FIXTURE_SCRIPT), "-Title", title])
    time.sleep(2.5)
    try:
        yield title
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)


async def test_read_accessibility_tree_finds_real_elements(automation_target):
    result = await application_read_accessibility_tree(ReadAccessibilityTreeArgs(window_title=automation_target))

    assert result.success
    names = {element["name"] for element in result.data["elements"]}
    assert "NameEntry" in names
    assert "Submit" in names


async def test_read_accessibility_tree_missing_window():
    result = await application_read_accessibility_tree(
        ReadAccessibilityTreeArgs(window_title="Definitely Not A Real Window Title XYZ")
    )
    assert not result.success


async def test_enter_text_and_confirm_readback(automation_target):
    result = await application_enter_text(
        EnterTextArgs(window_title=automation_target, element="NameEntry", text="EchoMind")
    )

    assert result.success
    assert result.data["confirmed_value"] == "EchoMind"


async def test_click_element(automation_target):
    result = await application_click_element(ClickElementArgs(window_title=automation_target, element="Submit"))

    assert result.success
    assert result.data["control_type"] == "ButtonControl"


async def test_click_missing_element_fails_cleanly(automation_target):
    result = await application_click_element(
        ClickElementArgs(window_title=automation_target, element="Definitely Not A Real Button")
    )
    assert not result.success


async def test_send_shortcut(automation_target):
    result = await application_send_shortcut(SendShortcutArgs(window_title=automation_target, shortcut="Ctrl+A"))
    assert result.success
