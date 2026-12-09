from __future__ import annotations

import json
import re
import pathlib
import sqlite3
import time
from typing import Any

_WORD = re.compile(r"[a-z0-9']+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class AloraStore:
    """SQLite-backed store for per-session memory facts and routine/medication context.

    Memory retrieval here is lexical overlap + recency. The sqlite-vec embedding index is
    added in M3; the retrieve_memory interface is the seam for it.
    """

    def __init__(self, path: str = "data/alora.db"):
        if path != ":memory:":
            parent = pathlib.Path(path).parent
            if str(parent):
                parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS memory (session_id TEXT, text TEXT, ts REAL)"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS kv (session_id TEXT, kind TEXT, data TEXT, "
            "PRIMARY KEY (session_id, kind))"
        )
        self._db.commit()

    def add_memory(self, session_id: str, text: str) -> None:
        self._db.execute(
            "INSERT INTO memory (session_id, text, ts) VALUES (?, ?, ?)",
            (session_id, text, time.time()),
        )
        self._db.commit()

    def retrieve_memory(self, session_id: str, query: str, k: int = 5) -> list[str]:
        rows = self._db.execute(
            "SELECT text, ts FROM memory WHERE session_id = ?", (session_id,)
        ).fetchall()
        q = _tokens(query)
        scored = []
        for text, ts in rows:
            overlap = len(q & _tokens(text))
            if overlap:
                scored.append((overlap, ts, text))
        scored.sort(key=lambda r: (r[0], r[1]), reverse=True)
        return [text for _, _, text in scored[:k]]

    def set_routine(self, session_id: str, routine: dict[str, Any]) -> None:
        self._put(session_id, "routine", routine)

    def get_routine(self, session_id: str) -> dict[str, Any]:
        return self._get(session_id, "routine") or {}

    def set_medications(self, session_id: str, meds: list[dict[str, Any]]) -> None:
        self._put(session_id, "medication_log", meds)

    def get_medications(self, session_id: str) -> list[dict[str, Any]]:
        return self._get(session_id, "medication_log") or []

    def _put(self, session_id: str, kind: str, data: Any) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO kv (session_id, kind, data) VALUES (?, ?, ?)",
            (session_id, kind, json.dumps(data, ensure_ascii=False)),
        )
        self._db.commit()

    def _get(self, session_id: str, kind: str) -> Any:
        row = self._db.execute(
            "SELECT data FROM kv WHERE session_id = ? AND kind = ?", (session_id, kind)
        ).fetchone()
        return json.loads(row[0]) if row else None
