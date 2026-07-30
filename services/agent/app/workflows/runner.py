from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from .project_start import ProjectStartState, build_project_start_graph


class WorkflowRunner:
    """Owns the checkpointed project-start graph. One SQLite-backed
    checkpointer for the process lifetime (lazy-singleton pattern, same as
    the STT/TTS/OS-adapter/browser modules) so a workflow paused at an
    approval gate survives a service restart and can still be resumed."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._checkpointer_cm = None
        self._checkpointer: AsyncSqliteSaver | None = None
        self._graph = None

    async def _ensure_ready(self):
        if self._graph is None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._checkpointer_cm = AsyncSqliteSaver.from_conn_string(str(self._db_path))
            self._checkpointer = await self._checkpointer_cm.__aenter__()
            self._graph = build_project_start_graph().compile(checkpointer=self._checkpointer)
        return self._graph

    async def close(self) -> None:
        if self._checkpointer_cm is not None:
            await self._checkpointer_cm.__aexit__(None, None, None)
            self._checkpointer_cm = None
            self._checkpointer = None
            self._graph = None

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    def _to_event(result: dict[str, Any]) -> dict[str, Any]:
        interrupts = result.get("__interrupt__")
        if interrupts:
            return {"status": "interrupted", "question": interrupts[0].value, "steps": result.get("steps", [])}
        return {
            "status": "cancelled" if result.get("error") == "cancelled" else "completed",
            "steps": result.get("steps", []),
            "error": result.get("error"),
        }

    async def run(self, thread_id: str, working_directory: str) -> dict[str, Any]:
        graph = await self._ensure_ready()
        initial_state: ProjectStartState = {
            "working_directory": working_directory,
            "steps": [],
            "project_type": "",
            "needs_install": False,
            "pid": None,
            "health_ok": False,
            "error": None,
        }
        result = await graph.ainvoke(initial_state, config=self._config(thread_id))
        return self._to_event(result)

    async def resume(self, thread_id: str, approved: bool) -> dict[str, Any]:
        graph = await self._ensure_ready()
        result = await graph.ainvoke(Command(resume=approved), config=self._config(thread_id))
        return self._to_event(result)

    async def cancel(self, thread_id: str) -> bool:
        graph = await self._ensure_ready()
        state = await graph.aget_state(self._config(thread_id))
        if not state.next:
            return False
        await graph.ainvoke(Command(resume=False), config=self._config(thread_id))
        return True

    async def list_pending(self) -> list[dict[str, Any]]:
        graph = await self._ensure_ready()

        # Fully drain alist() into a plain list of thread ids before making
        # any aget_state() calls. Both need the checkpointer's internal
        # lock, which isn't reentrant -- calling aget_state() while still
        # iterating alist() deadlocks on that lock (confirmed live: it hung
        # until an outer timeout cancelled it, with the traceback pointing
        # straight at `async with self.lock` inside aget_tuple).
        seen_threads: set[str] = set()
        thread_ids: list[str] = []
        async for checkpoint_tuple in self._checkpointer.alist(None):
            thread_id = checkpoint_tuple.config["configurable"]["thread_id"]
            if thread_id not in seen_threads:
                seen_threads.add(thread_id)
                thread_ids.append(thread_id)

        pending: list[dict[str, Any]] = []
        for thread_id in thread_ids:
            state = await graph.aget_state(self._config(thread_id))
            if state.next:
                pending.append(
                    {
                        "thread_id": thread_id,
                        "working_directory": state.values.get("working_directory"),
                        "steps": state.values.get("steps", []),
                    }
                )

        return pending


_runner: WorkflowRunner | None = None


def get_workflow_runner() -> WorkflowRunner:
    global _runner
    if _runner is None:
        from ..config import get_settings

        _runner = WorkflowRunner(get_settings().workflows_db_path)
    return _runner
