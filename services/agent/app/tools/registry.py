from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Type

from pydantic import BaseModel

from ..result import ToolResult

__all__ = ["ToolResult", "ToolHandler", "ToolSpec", "ToolRegistry", "default_registry", "tool"]

ToolHandler = Callable[[BaseModel], Awaitable[ToolResult]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: Type[BaseModel]
    handler: ToolHandler
    reversible: bool = True


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def all(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def as_openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.args_model.model_json_schema(),
                },
            }
            for spec in self._tools.values()
        ]

    async def dispatch(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        spec = self.get(name)
        if spec is None:
            return ToolResult(success=False, output=f"Unknown tool: {name}")

        try:
            args = spec.args_model.model_validate(arguments)
        except Exception as exc:
            return ToolResult(success=False, output=f"Invalid arguments: {exc}")

        try:
            return await spec.handler(args)
        except Exception as exc:
            return ToolResult(success=False, output=f"Tool execution failed: {exc}")


default_registry = ToolRegistry()


def tool(name: str, description: str, args_model: Type[BaseModel], reversible: bool = True):
    def decorator(handler: ToolHandler) -> ToolHandler:
        default_registry.register(
            ToolSpec(
                name=name,
                description=description,
                args_model=args_model,
                handler=handler,
                reversible=reversible,
            )
        )
        return handler

    return decorator
