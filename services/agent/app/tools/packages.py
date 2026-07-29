from __future__ import annotations

import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from ._process import run_argv
from .registry import ToolResult, tool

PACKAGE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._:@/+-]+$")


def _validate_package_name(name: str) -> str | None:
    if not name or not PACKAGE_NAME_PATTERN.match(name) or name.startswith("-"):
        return f"Invalid package name: {name!r}"
    return None


@dataclass(frozen=True)
class PackageManagerSpec:
    name: str
    install_argv: Callable[[str], list[str]]
    list_argv: Callable[[], list[str]]


# Explicit, fixed argv templates per manager -- the model can only ever supply
# a package *name*, never a command. This is deliberately not a generic
# "install anything" shell tool.
WINDOWS_MANAGERS = [
    PackageManagerSpec(
        "winget",
        lambda pkg: ["winget", "install", "--id", pkg, "-e", "--accept-source-agreements", "--accept-package-agreements"],
        lambda: ["winget", "list"],
    ),
    PackageManagerSpec("choco", lambda pkg: ["choco", "install", pkg, "-y"], lambda: ["choco", "list", "--local-only"]),
]

LINUX_MANAGERS = [
    PackageManagerSpec("apt", lambda pkg: ["apt-get", "install", "-y", pkg], lambda: ["apt", "list", "--installed"]),
    PackageManagerSpec("dnf", lambda pkg: ["dnf", "install", "-y", pkg], lambda: ["dnf", "list", "installed"]),
    PackageManagerSpec("pacman", lambda pkg: ["pacman", "-S", "--noconfirm", pkg], lambda: ["pacman", "-Q"]),
    PackageManagerSpec(
        "zypper", lambda pkg: ["zypper", "install", "-y", pkg], lambda: ["zypper", "search", "--installed-only"]
    ),
    PackageManagerSpec(
        "flatpak", lambda pkg: ["flatpak", "install", "-y", "flathub", pkg], lambda: ["flatpak", "list"]
    ),
]


def _candidate_managers() -> list[PackageManagerSpec]:
    return WINDOWS_MANAGERS if sys.platform == "win32" else LINUX_MANAGERS


def select_manager(requested: str | None) -> tuple[PackageManagerSpec | None, str | None]:
    """Pick a package manager: the requested one if given and available, else
    the first available candidate in priority order."""
    candidates = _candidate_managers()

    if requested:
        for spec in candidates:
            if spec.name == requested:
                if shutil.which(spec.name) is None:
                    return None, f"{requested} is not installed or not on PATH."
                return spec, None
        return None, f"Unknown or unsupported package manager: {requested!r}. Available: {[c.name for c in candidates]}"

    for spec in candidates:
        if shutil.which(spec.name) is not None:
            return spec, None

    return None, f"No supported package manager found on PATH (tried: {[c.name for c in candidates]})."


class PackageInstallArgs(BaseModel):
    package: str = Field(description="Package name/id to install")
    manager: str | None = Field(default=None, description="Force a specific manager (e.g. 'winget'); auto-detected otherwise")


@tool(
    name="package.install",
    description=(
        "Install a package via the system's package manager (winget/choco on Windows; "
        "apt/dnf/pacman/zypper/flatpak on Linux, whichever is available)."
    ),
    args_model=PackageInstallArgs,
)
async def package_install(args: PackageInstallArgs) -> ToolResult:
    invalid = _validate_package_name(args.package)
    if invalid:
        return ToolResult(success=False, output=invalid)

    spec, error = select_manager(args.manager)
    if error:
        return ToolResult(success=False, output=error)

    executable, *arguments = spec.install_argv(args.package)
    return await run_argv(executable, arguments, Path.home(), timeout_seconds=600)


class PackageListInstalledArgs(BaseModel):
    manager: str | None = Field(default=None, description="Force a specific manager; auto-detected otherwise")


@tool(
    name="package.list_installed",
    description="List installed packages via the system's package manager.",
    args_model=PackageListInstalledArgs,
)
async def package_list_installed(args: PackageListInstalledArgs) -> ToolResult:
    spec, error = select_manager(args.manager)
    if error:
        return ToolResult(success=False, output=error)

    executable, *arguments = spec.list_argv()
    return await run_argv(executable, arguments, Path.home(), timeout_seconds=60)
