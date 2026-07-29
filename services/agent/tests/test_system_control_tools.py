from app.tools.system_control import (
    EmptyArgs,
    ScreenshotArgs,
    system_get_volume,
    system_screenshot,
)


async def test_system_get_volume_delegates_to_adapter():
    result = await system_get_volume(EmptyArgs())
    assert result.success
    assert "percentage" in result.data


async def test_screenshot_rejects_missing_parent_directory():
    result = await system_screenshot(ScreenshotArgs(output_path="Z:\\definitely\\missing\\shot.png"))
    assert not result.success
    assert "does not exist" in result.output.lower()


async def test_screenshot_writes_to_valid_directory(tmp_path):
    output_path = tmp_path / "shot.png"

    result = await system_screenshot(ScreenshotArgs(output_path=str(output_path)))

    assert result.success
    assert output_path.exists()
