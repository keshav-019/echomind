from .registry import default_registry
from . import (  # noqa: F401  (imports register tools as a side effect)
    application,
    browser_tools,
    code_tools,
    desktop_automation_tools,
    docker_tools,
    filesystem,
    git_tools,
    memory_tools,
    packages,
    process_tools,
    project_tools,
    smarthome_tools,
    system,
    system_control,
    terminal,
    windows_control,
    workflow_tools,
    workspace_tools,
)

__all__ = ["default_registry"]
