from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class WorkspacesStore:
    """JSON-backed named workspaces: richer than a routine (Phase 7) -- each
    one also carries a description and the project paths it's tied to, so
    workspace.start can surface relevant semantic-memory notes (common
    failures, environment requirements) when it runs.

    {"CareerOS": {"description": ..., "project_paths": [...], "steps": [{"tool": ..., "arguments": {...}}, ...]}}
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def _read(self) -> dict[str, dict[str, Any]]:
        if not self._path.exists():
            return {}
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _write(self, data: dict[str, dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def save(self, name: str, description: str, project_paths: list[str], steps: list[dict[str, Any]]) -> None:
        data = self._read()
        data[name] = {"description": description, "project_paths": project_paths, "steps": steps}
        self._write(data)

    def list(self) -> list[str]:
        return sorted(self._read().keys())

    def get(self, name: str) -> dict[str, Any] | None:
        return self._read().get(name)

    def delete(self, name: str) -> bool:
        data = self._read()
        if name not in data:
            return False
        del data[name]
        self._write(data)
        return True


_store: WorkspacesStore | None = None


def get_workspaces_store() -> WorkspacesStore:
    global _store
    if _store is None:
        from ..config import get_settings

        _store = WorkspacesStore(get_settings().workspaces_path)
    return _store
