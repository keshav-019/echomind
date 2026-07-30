import os

from app.tools.filesystem import (
    FilesystemReadArgs,
    FilesystemSearchArgs,
    filesystem_read,
    filesystem_search,
)
from app.tools.process_tools import ProcessListArgs, process_list
from app.tools.registry import default_registry
from app.tools.system import SystemInfoArgs, system_info


async def test_filesystem_search_finds_matching_files(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "b.py").write_text("print(1)")

    result = await filesystem_search(FilesystemSearchArgs(directory=str(tmp_path), pattern="*.py"))

    assert result.success
    assert result.data["matches"] == [str(tmp_path / "b.py")]


async def test_filesystem_search_missing_directory():
    result = await filesystem_search(FilesystemSearchArgs(directory="definitely-missing-dir-xyz"))
    assert not result.success


async def test_filesystem_read_returns_content(tmp_path):
    file_path = tmp_path / "note.txt"
    file_path.write_text("hello world")

    result = await filesystem_read(FilesystemReadArgs(path=str(file_path)))

    assert result.success
    assert "hello world" in result.output


async def test_filesystem_read_truncates_long_files(tmp_path):
    file_path = tmp_path / "big.txt"
    file_path.write_text("x" * 100)

    result = await filesystem_read(FilesystemReadArgs(path=str(file_path), max_bytes=10))

    assert result.success
    assert result.output.startswith("x" * 10)
    assert "truncated" in result.output


async def test_filesystem_read_missing_file(tmp_path):
    result = await filesystem_read(FilesystemReadArgs(path=str(tmp_path / "nope.txt")))
    assert not result.success


async def test_system_info_reports_os():
    result = await system_info(SystemInfoArgs())
    assert result.success
    assert result.data["os"]


async def test_process_list_includes_current_process():
    result = await process_list(ProcessListArgs(limit=500))
    assert result.success
    pids = [p["pid"] for p in result.data["processes"]]
    assert os.getpid() in pids


def test_registry_has_all_phase_one_tools():
    names = {spec.name for spec in default_registry.all()}
    assert {
        "filesystem.search",
        "filesystem.read",
        "process.list",
        "application.open",
        "terminal.run",
        "system.info",
    } <= names


def test_registry_has_all_phase_two_tools():
    names = {spec.name for spec in default_registry.all()}
    assert {
        "git.status",
        "git.diff",
        "git.create_branch",
        "git.stage_files",
        "git.commit",
        "git.restore",
        "docker.list_containers",
        "docker.inspect_logs",
        "docker.compose_up",
        "docker.compose_down",
        "project.detect",
        "project.install_dependencies",
        "project.run_tests",
        "project.build",
        "project.start",
        "code.search_symbol",
        "code.open_in_editor",
    } <= names


def test_registry_has_all_phase_three_tools():
    names = {spec.name for spec in default_registry.all()}
    assert {
        "system.get_volume",
        "system.set_volume",
        "clipboard.read",
        "clipboard.write",
        "system.notify",
        "system.screenshot",
        "system.list_wifi_networks",
        "application.list_windows",
        "application.focus_window",
        "application.close_window",
        "package.install",
        "package.list_installed",
    } <= names


def test_registry_has_all_phase_five_tools():
    names = {spec.name for spec in default_registry.all()}
    assert {
        "application.read_accessibility_tree",
        "application.click_element",
        "application.enter_text",
        "application.send_shortcut",
        "system.read_screen_text",
        "browser.navigate",
        "browser.read_page",
        "browser.click",
        "browser.fill",
    } <= names


def test_registry_has_all_phase_six_tools():
    names = {spec.name for spec in default_registry.all()}
    assert {
        "workflow.start_project",
        "workflow.cancel",
        "workflow.list_pending",
        "schedule.create_workflow_run",
    } <= names


def test_registry_has_all_phase_seven_tools():
    names = {spec.name for spec in default_registry.all()}
    assert {
        "memory.set_preference",
        "memory.get_preferences",
        "memory.remember",
        "memory.recall",
        "routine.save",
        "routine.list",
        "routine.delete",
        "routine.run",
        "routine.detect_candidates",
    } <= names


def test_registry_has_all_phase_eight_tools():
    names = {spec.name for spec in default_registry.all()}
    assert {
        "smarthome.list_devices",
        "smarthome.get_state",
        "smarthome.call_service",
    } <= names


def test_registry_has_all_workspace_tools():
    names = {spec.name for spec in default_registry.all()}
    assert {
        "workspace.save",
        "workspace.list",
        "workspace.get",
        "workspace.delete",
        "workspace.start",
    } <= names
