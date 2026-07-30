from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class PreferencesStore:
    """A small JSON-backed key/value store, e.g. {"preferred_editor": "vscode"}."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def _read(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def get_all(self) -> dict[str, Any]:
        return self._read()

    def set(self, key: str, value: Any) -> None:
        data = self._read()
        data[key] = value
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(data, indent=2), encoding="utf-8")


_store: PreferencesStore | None = None


def get_preferences_store() -> PreferencesStore:
    global _store
    if _store is None:
        from ..config import get_settings

        _store = PreferencesStore(get_settings().preferences_path)
    return _store
