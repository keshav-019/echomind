from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChatSession:
    """Per-connection chat history and in-flight approval requests."""

    history: list[dict[str, Any]] = field(default_factory=list)
    _pending_approvals: dict[str, asyncio.Future] = field(default_factory=dict)

    def new_approval_future(self, call_id: str) -> asyncio.Future:
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending_approvals[call_id] = future
        return future

    def resolve_approval(self, call_id: str, approved: bool) -> bool:
        future = self._pending_approvals.pop(call_id, None)
        if future is None or future.done():
            return False
        future.set_result(approved)
        return True
