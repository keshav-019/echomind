import sys

from app.tools.project_tools import (
    ProjectCommandArgs,
    ProjectDetectArgs,
    _detect_project,
    project_detect,
    project_run_tests,
    project_start,
)


async def test_detects_node_project(tmp_path):
    (tmp_path / "package.json").write_text("{}")

    result = await project_detect(ProjectDetectArgs(working_directory=str(tmp_path)))

    assert result.success
    assert result.data["type"] == "node"
    assert result.data["test_command"] == ["npm", "test"]


def test_detects_python_project_with_requirements(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n")

    info = _detect_project(tmp_path)

    assert info.type == "python"
    assert info.install_command == ["pip", "install", "-r", "requirements.txt"]
    assert info.test_command == ["pytest"]
    assert info.build_command is None


async def test_unknown_project_has_no_default_commands(tmp_path):
    result = await project_detect(ProjectDetectArgs(working_directory=str(tmp_path)))

    assert result.success
    assert result.data["type"] == "unknown"


async def test_run_tests_without_detection_or_override_fails(tmp_path):
    result = await project_run_tests(ProjectCommandArgs(working_directory=str(tmp_path)))

    assert not result.success
    assert "No default test command" in result.output


async def test_run_tests_with_command_override(tmp_path):
    result = await project_run_tests(
        ProjectCommandArgs(working_directory=str(tmp_path), command_override=[sys.executable, "-c", "print('ok')"])
    )

    assert result.success
    assert "ok" in result.output


async def test_project_start_returns_immediately_for_long_running_process(tmp_path):
    result = await project_start(
        ProjectCommandArgs(
            working_directory=str(tmp_path),
            command_override=[sys.executable, "-c", "import time; time.sleep(5)"],
        )
    )

    assert result.success
    assert result.data["pid"]


async def test_project_start_reports_immediate_failure(tmp_path):
    result = await project_start(
        ProjectCommandArgs(
            working_directory=str(tmp_path),
            command_override=[sys.executable, "-c", "import sys; sys.exit(1)"],
        )
    )

    assert not result.success
