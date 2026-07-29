import sys

import pytest

from app.os_adapters import get_os_adapter

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="live OS-control tests only run on Windows here")


@pytest.fixture
async def adapter():
    return get_os_adapter()


async def test_get_volume_reports_percentage(adapter):
    result = await adapter.get_volume()
    assert result.success
    assert 0 <= result.data["percentage"] <= 100


async def test_set_volume_roundtrip_restores_original(adapter):
    original = await adapter.get_volume()
    assert original.success
    original_pct = original.data["percentage"]

    try:
        set_result = await adapter.set_volume(37)
        assert set_result.success
        assert set_result.data["percentage"] == 37

        confirm = await adapter.get_volume()
        assert confirm.data["percentage"] == 37
    finally:
        await adapter.set_volume(original_pct)


async def test_set_volume_clamps_out_of_range(adapter):
    original = await adapter.get_volume()
    try:
        result = await adapter.set_volume(500)
        assert result.data["percentage"] == 100
    finally:
        await adapter.set_volume(original.data["percentage"])


async def test_clipboard_roundtrip_restores_original(adapter):
    original = await adapter.read_clipboard()
    original_text = original.output if original.success else None

    try:
        write_result = await adapter.write_clipboard("echomind-test-clipboard-value")
        assert write_result.success

        read_result = await adapter.read_clipboard()
        assert read_result.success
        assert read_result.output.strip() == "echomind-test-clipboard-value"
    finally:
        if original_text is not None:
            await adapter.write_clipboard(original_text)


async def test_list_windows_returns_structured_data(adapter):
    result = await adapter.list_windows()
    assert result.success
    assert isinstance(result.data["windows"], list)


async def test_focus_window_missing_title_reports_not_found(adapter):
    result = await adapter.focus_window("definitely-not-a-real-window-title-xyz")
    assert not result.success


async def test_close_window_missing_title_reports_not_found(adapter):
    # Deliberately never tested against a real window: that would kill a real process.
    result = await adapter.close_window("definitely-not-a-real-window-title-xyz")
    assert not result.success


async def test_screenshot_writes_a_real_image_file(adapter, tmp_path):
    output_path = tmp_path / "shot.png"

    result = await adapter.screenshot(output_path)

    assert result.success
    assert output_path.exists()
    assert output_path.stat().st_size > 0


async def test_list_wifi_networks_does_not_raise(adapter):
    result = await adapter.list_wifi_networks()
    assert result.output
