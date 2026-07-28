from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class AuditRecord:
    request: str
    tool: str
    arguments: dict[str, Any]
    risk: int
    approved_by_user: bool | None
    started_at: str
    completed_at: str
    result: str
    reversible: bool


class AuditLogger:
    """Appends one JSON line per executed tool call."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: AuditRecord) -> None:
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(entry)) + "\n")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_logger: AuditLogger | None = None


def get_audit_logger() -> AuditLogger:
    global _logger
    if _logger is None:
        from .config import get_settings

        _logger = AuditLogger(get_settings().audit_log_path)
    return _logger
