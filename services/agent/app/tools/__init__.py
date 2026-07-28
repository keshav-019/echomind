from .registry import default_registry
from . import application, filesystem, process_tools, system, terminal  # noqa: F401  (registers tools)

__all__ = ["default_registry"]
