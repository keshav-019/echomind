from __future__ import annotations

import asyncio

import uiautomation as auto

from ..result import ToolResult

MAX_TREE_DEPTH = 12
INTERACTIVE_CONTROL_TYPES = {
    "ButtonControl",
    "EditControl",
    "DocumentControl",
    "CheckBoxControl",
    "ComboBoxControl",
    "ListItemControl",
    "MenuItemControl",
    "RadioButtonControl",
    "TabItemControl",
    "HyperlinkControl",
}

MODIFIER_KEYS = {"ctrl": "Ctrl", "control": "Ctrl", "alt": "Alt", "shift": "Shift", "win": "Win", "windows": "Win", "cmd": "Win"}
SPECIAL_KEYS = {
    "enter": "{Enter}",
    "esc": "{Esc}",
    "escape": "{Esc}",
    "tab": "{Tab}",
    "delete": "{Delete}",
    "del": "{Delete}",
    "space": "{Space}",
    "backspace": "{Backspace}",
}


def _to_send_keys_syntax(shortcut: str) -> str:
    parts = [part.strip() for part in shortcut.split("+") if part.strip()]
    if not parts:
        return ""

    *modifiers, key = parts
    prefix = "".join(f"{{{MODIFIER_KEYS.get(mod.lower(), mod)}}}" for mod in modifiers)

    key_lower = key.lower()
    if key_lower in SPECIAL_KEYS:
        return prefix + SPECIAL_KEYS[key_lower]
    if len(key) == 1:
        return prefix + key
    return prefix + "{" + key + "}"


def _describe(control: auto.Control) -> dict:
    return {
        "name": control.Name,
        "control_type": control.ControlTypeName,
        "automation_id": control.AutomationId,
        "interactive": control.ControlTypeName in INTERACTIVE_CONTROL_TYPES,
    }


def _find_window_sync(title: str) -> tuple[auto.Control | None, str | None]:
    # Exact match first: a loose substring match risks silently acting on the
    # wrong window if the user has more than one matching title open (found
    # this for real while testing -- a stray pre-existing window matched
    # before an exact-match-first policy was added).
    exact = auto.WindowControl(searchDepth=1, Name=title)
    if exact.Exists(1):
        return exact, None

    candidates = [
        w
        for w in auto.GetRootControl().GetChildren()
        if w.ControlTypeName == "WindowControl" and title.lower() in (w.Name or "").lower()
    ]
    if not candidates:
        return None, f"No window found matching {title!r}."
    if len(candidates) > 1:
        names = [w.Name for w in candidates]
        return None, f"Multiple windows match {title!r}: {names}. Use one of these exact titles."
    return candidates[0], None


def _find_element_sync(window: auto.Control, identifier: str) -> tuple[auto.Control | None, str | None]:
    by_id = window.Control(searchDepth=20, AutomationId=identifier)
    if by_id.Exists(1):
        return by_id, None

    by_name = window.Control(searchDepth=20, Name=identifier)
    if by_name.Exists(1):
        return by_name, None

    return None, f"No element found matching {identifier!r} in this window."


def _read_tree_sync(title: str, max_elements: int) -> ToolResult:
    window, error = _find_window_sync(title)
    if error:
        return ToolResult(success=False, output=error)

    elements = []
    for control, _depth in auto.WalkControl(window, includeTop=False, maxDepth=MAX_TREE_DEPTH):
        if not control.Name and control.ControlTypeName not in INTERACTIVE_CONTROL_TYPES:
            continue
        elements.append(_describe(control))
        if len(elements) >= max_elements:
            break

    return ToolResult(success=True, output=f"{len(elements)} element(s).", data={"elements": elements})


def _click_element_sync(title: str, element: str) -> ToolResult:
    window, error = _find_window_sync(title)
    if error:
        return ToolResult(success=False, output=error)

    target, error = _find_element_sync(window, element)
    if error:
        return ToolResult(success=False, output=error)

    try:
        target.Click(simulateMove=False)
    except Exception as exc:
        return ToolResult(success=False, output=f"Click failed: {exc}")

    return ToolResult(success=True, output=f"Clicked {element!r}.", data=_describe(target))


def _enter_text_sync(title: str, element: str, text: str) -> ToolResult:
    window, error = _find_window_sync(title)
    if error:
        return ToolResult(success=False, output=error)

    target, error = _find_element_sync(window, element)
    if error:
        return ToolResult(success=False, output=error)

    # Use the pattern object GetPattern() returns directly rather than typed
    # convenience methods like target.GetValuePattern(): _find_element_sync's
    # generic Control() search can return a plain Control instance that
    # doesn't expose those (hit this for real -- AttributeError on the first
    # live test against Notepad's DocumentControl found by name).
    value_pattern = target.GetPattern(auto.PatternId.ValuePattern)
    try:
        if value_pattern is not None:
            value_pattern.SetValue(text)
        else:
            target.SetFocus()
            auto.SendKeys(text)
    except Exception as exc:
        return ToolResult(success=False, output=f"Could not enter text: {exc}")

    # Verify what actually landed, not just that the call didn't raise.
    confirmed_value = None
    refreshed_pattern = target.GetPattern(auto.PatternId.ValuePattern)
    if refreshed_pattern is not None:
        confirmed_value = refreshed_pattern.Value

    return ToolResult(success=True, output="Text entered.", data={"confirmed_value": confirmed_value})


def _send_shortcut_sync(title: str, shortcut: str) -> ToolResult:
    window, error = _find_window_sync(title)
    if error:
        return ToolResult(success=False, output=error)

    keys = _to_send_keys_syntax(shortcut)
    if not keys:
        return ToolResult(success=False, output=f"Could not interpret shortcut: {shortcut!r}")

    try:
        window.SetFocus()
        auto.SendKeys(keys)
    except Exception as exc:
        return ToolResult(success=False, output=f"Could not send shortcut: {exc}")

    return ToolResult(success=True, output=f"Sent {shortcut!r} to {title!r}.")


class WindowsDesktopAutomation:
    async def read_accessibility_tree(self, window_title: str, max_elements: int = 200) -> ToolResult:
        return await asyncio.to_thread(_read_tree_sync, window_title, max_elements)

    async def click_element(self, window_title: str, element: str) -> ToolResult:
        return await asyncio.to_thread(_click_element_sync, window_title, element)

    async def enter_text(self, window_title: str, element: str, text: str) -> ToolResult:
        return await asyncio.to_thread(_enter_text_sync, window_title, element, text)

    async def send_shortcut(self, window_title: str, shortcut: str) -> ToolResult:
        return await asyncio.to_thread(_send_shortcut_sync, window_title, shortcut)
