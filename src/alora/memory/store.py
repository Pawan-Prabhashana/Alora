from __future__ import annotations

import json
import pathlib
import re
import sqlite3
import time
from typing import Any

_WORD = re.compile(r"[a-z0-9']+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class AloraStore:
    """SQLite-backed store for per-session memory, routine/medication context, and caregiver alerts.

    Memory retrieval is lexical overlap + recency. The sqlite-vec embedding index is added in
    M3; retrieve_memory is the seam for it.
    """

    def __init__(self, path: str = "data/alora.db"):
        if path != ":memory:":
            pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS memory (session_id TEXT, text TEXT, ts REAL)")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS kv (session_id TEXT, kind TEXT, data TEXT, "
            "PRIMARY KEY (session_id, kind))"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "session_id TEXT, ts REAL, priority TEXT, note TEXT, categories TEXT, "
            "patient_text TEXT, reply TEXT, status TEXT)"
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

    def add_alert(
        self,
        session_id: str,
        *,
        priority: str,
        note: str,
        categories: list[str],
        patient_text: str,
        reply: str,
    ) -> int:
        cur = self._db.execute(
            "INSERT INTO alerts (session_id, ts, priority, note, categories, patient_text, "
            "reply, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')",
            (session_id, time.time(), priority, note, json.dumps(categories, ensure_ascii=False),
             patient_text, reply),
        )
        self._db.commit()
        return int(cur.lastrowid)

    def list_alerts(self, session_id: str | None = None, status: str = "pending") -> list[dict[str, Any]]:
        if session_id is None:
            rows = self._db.execute(
                "SELECT id, session_id, ts, priority, note, categories, patient_text, reply, status "
                "FROM alerts WHERE status = ? ORDER BY ts DESC", (status,)
            ).fetchall()
        else:
            rows = self._db.execute(
                "SELECT id, session_id, ts, priority, note, categories, patient_text, reply, status "
                "FROM alerts WHERE session_id = ? AND status = ? ORDER BY ts DESC",
                (session_id, status),
            ).fetchall()
        cols = ["id", "session_id", "ts", "priority", "note", "categories", "patient_text", "reply", "status"]
        out = []
        for r in rows:
            d = dict(zip(cols, r))
            d["categories"] = json.loads(d["categories"]) if d["categories"] else []
            out.append(d)
        return out

    def acknowledge_alert(self, alert_id: int) -> None:
        self._db.execute("UPDATE alerts SET status = 'acknowledged' WHERE id = ?", (alert_id,))
        self._db.commit()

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
