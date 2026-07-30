from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sqlite_vec

EMBEDDING_DIM = 384
MODEL_NAME = "BAAI/bge-small-en-v1.5"


class SemanticMemory:
    """Local semantic memory: SQLite + sqlite-vec for storage/search, fastembed
    (ONNX, no torch) for embeddings -- both lazily loaded on first use, same
    pattern as the STT/TTS modules. Doubles as per-project memory via the
    optional project_path tag/filter rather than a second store."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._model = None

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            # check_same_thread=False: the connection is lazily created
            # inside whichever asyncio.to_thread() worker thread calls
            # first (remember()/recall()), but close() is called directly
            # from the main thread -- sqlite3's default thread affinity
            # check rejects that cross-thread use (hit this live: close()
            # raised ProgrammingError). All access here is already
            # effectively sequential (each to_thread call is awaited before
            # the next), so this is safe.
            conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS notes ("
                "id INTEGER PRIMARY KEY, text TEXT NOT NULL, project_path TEXT, created_at TEXT NOT NULL)"
            )
            conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS note_vectors USING vec0(embedding float[{EMBEDDING_DIM}])"
            )
            conn.commit()
            self._conn = conn
        return self._conn

    def _embed_one(self, text: str) -> list[float]:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=MODEL_NAME)
        return list(next(iter(self._model.embed([text]))))

    def _remember_sync(self, text: str, project_path: str | None) -> int:
        conn = self._connection()
        embedding = self._embed_one(text)
        cursor = conn.execute(
            "INSERT INTO notes (text, project_path, created_at) VALUES (?, ?, ?)",
            (text, project_path, datetime.now(timezone.utc).isoformat()),
        )
        note_id = cursor.lastrowid
        conn.execute(
            "INSERT INTO note_vectors (rowid, embedding) VALUES (?, ?)",
            (note_id, sqlite_vec.serialize_float32(embedding)),
        )
        conn.commit()
        return note_id

    def _recall_sync(self, query: str, project_path: str | None, limit: int) -> list[dict[str, Any]]:
        conn = self._connection()
        embedding = self._embed_one(query)

        # Over-fetch then filter by project_path in Python: simpler than
        # composing sqlite-vec's MATCH with a join-time WHERE, and these
        # result sets are small enough that it doesn't matter.
        fetch_limit = limit * 4 if project_path else limit
        rows = conn.execute(
            "SELECT rowid, distance FROM note_vectors WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
            (sqlite_vec.serialize_float32(embedding), fetch_limit),
        ).fetchall()

        results: list[dict[str, Any]] = []
        for rowid, distance in rows:
            note = conn.execute(
                "SELECT text, project_path, created_at FROM notes WHERE id = ?", (rowid,)
            ).fetchone()
            if note is None:
                continue
            text, note_project_path, created_at = note
            if project_path is not None and note_project_path != project_path:
                continue
            results.append(
                {
                    "text": text,
                    "project_path": note_project_path,
                    "created_at": created_at,
                    "distance": distance,
                }
            )
            if len(results) >= limit:
                break

        return results

    async def remember(self, text: str, project_path: str | None = None) -> int:
        return await asyncio.to_thread(self._remember_sync, text, project_path)

    async def recall(self, query: str, project_path: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._recall_sync, query, project_path, limit)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


_memory: SemanticMemory | None = None


def get_semantic_memory() -> SemanticMemory:
    global _memory
    if _memory is None:
        from ..config import get_settings

        _memory = SemanticMemory(get_settings().semantic_memory_db_path)
    return _memory
