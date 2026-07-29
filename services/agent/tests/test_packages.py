from app.tools.packages import (
    PackageInstallArgs,
    PackageListInstalledArgs,
    _validate_package_name,
    package_install,
    package_list_installed,
    select_manager,
)


def test_validate_package_name_accepts_normal_names():
    assert _validate_package_name("Git.Git") is None
    assert _validate_package_name("build-essential") is None
    assert _validate_package_name("some.package_name123") is None


def test_validate_package_name_rejects_flag_like_input():
    assert _validate_package_name("--pre") is not None
    assert _validate_package_name("") is not None
    assert _validate_package_name("pkg; rm -rf /") is not None


def test_select_manager_rejects_unknown_manager_name():
    spec, error = select_manager("not-a-real-manager")
    assert spec is None
    assert "Unknown or unsupported" in error


def test_select_manager_auto_detects_an_available_manager():
    spec, error = select_manager(None)
    assert error is None
    assert spec is not None


async def test_package_install_rejects_invalid_name_before_running_anything():
    result = await package_install(PackageInstallArgs(package="--pre"))
    assert not result.success
    assert "Invalid package name" in result.output


async def test_package_list_installed_runs_for_real():
    # Read-only -- safe to actually run against whatever manager is detected.
    result = await package_list_installed(PackageListInstalledArgs())
    assert result.output
