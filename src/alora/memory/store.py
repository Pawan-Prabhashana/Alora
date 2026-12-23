from __future__ import annotations

import hashlib
import hmac
import json
import pathlib
import re
import secrets
import sqlite3
import threading
import time
from typing import Any

_WORD = re.compile(r"[a-z0-9']+")


# No 0/O or 1/I, so the code can be read out and typed without mistakes.
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _new_code() -> str:
    raw = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(12))
    return "-".join(raw[i:i + 4] for i in range(0, 12, 4))


def _hash_code(code: str, salt: bytes) -> bytes:
    normal = re.sub(r"[^A-Z0-9]", "", code.upper())
    return hashlib.pbkdf2_hmac("sha256", normal.encode("ascii"), salt, 100_000)


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class AloraStore:
    """SQLite-backed store for per-session memory, routine/medication context, and caregiver alerts.

    The connection is shared across threads (FastAPI serves sync endpoints from a threadpool),
    so it is opened with check_same_thread=False and every access is serialised with a lock.

    Memory retrieval is lexical overlap + recency. The sqlite-vec embedding index is added in
    M3; retrieve_memory is the seam for it.
    """

    def __init__(self, path: str = "data/alora.db"):
        if path != ":memory:":
            pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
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
            # Separate tables, so no caregiver query can return these rows and no gap in the
            # caregiver alert ids shows that one exists.
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS safeguarding_contact (session_id TEXT PRIMARY KEY, "
                "contact_id TEXT, name TEXT, phone TEXT, salt BLOB, code_hash BLOB)"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS safeguarding_alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id TEXT, contact_id TEXT, ts REAL, priority TEXT, note TEXT, "
                "patient_text TEXT, status TEXT)"
            )
            self._db.commit()

    def add_memory(self, session_id: str, text: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO memory (session_id, text, ts) VALUES (?, ?, ?)",
                (session_id, text, time.time()),
            )
            self._db.commit()

    def retrieve_memory(self, session_id: str, query: str, k: int = 5) -> list[str]:
        with self._lock:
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
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO alerts (session_id, ts, priority, note, categories, patient_text, "
                "reply, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')",
                (session_id, time.time(), priority, note, json.dumps(categories, ensure_ascii=False),
                 patient_text, reply),
            )
            self._db.commit()
            return int(cur.lastrowid)

    def list_alerts(self, session_id: str | None = None, status: str = "pending") -> list[dict[str, Any]]:
        cols = ["id", "session_id", "ts", "priority", "note", "categories", "patient_text", "reply", "status"]
        with self._lock:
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
        out = []
        for r in rows:
            d = dict(zip(cols, r))
            d["categories"] = json.loads(d["categories"]) if d["categories"] else []
            out.append(d)
        return out

    def acknowledge_alert(self, alert_id: int) -> None:
        with self._lock:
            self._db.execute("UPDATE alerts SET status = 'acknowledged' WHERE id = ?", (alert_id,))
            self._db.commit()

    def set_safeguarding_contact(
        self, session_id: str, name: str, phone: str, current_code: str | None = None
    ) -> str | None:
        """Save the contact and return their access code, which is shown once and never stored.

        Returns None if a contact exists and `current_code` is not theirs, so a caregiver cannot
        replace them. A new contact cannot read alerts that were sent to the previous one.
        """
        code, salt, contact_id = _new_code(), secrets.token_bytes(16), secrets.token_hex(8)
        with self._lock:
            row = self._contact_row(session_id)
            if row and not self._code_matches(row, current_code):
                return None
            self._db.execute(
                "INSERT OR REPLACE INTO safeguarding_contact "
                "(session_id, contact_id, name, phone, salt, code_hash) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, contact_id, name, phone, salt, _hash_code(code, salt)),
            )
            self._db.commit()
        return code

    def has_safeguarding_contact(self, session_id: str) -> bool:
        with self._lock:
            return self._contact_row(session_id) is not None

    def add_safeguarding_alert(self, session_id: str, *, priority: str, note: str, patient_text: str) -> bool:
        """Save a private alert. False means no contact is set, so nobody can read it."""
        with self._lock:
            row = self._contact_row(session_id)
            self._db.execute(
                "INSERT INTO safeguarding_alerts (session_id, contact_id, ts, priority, note, "
                "patient_text, status) VALUES (?, ?, ?, ?, ?, ?, 'pending')",
                (session_id, row[0] if row else None, time.time(), priority, note, patient_text),
            )
            self._db.commit()
        return row is not None

    def list_safeguarding_alerts(self, session_id: str, code: str | None) -> list[dict[str, Any]] | None:
        """The contact's pending alerts, or None if the code is wrong."""
        cols = ["id", "ts", "priority", "note", "patient_text"]
        with self._lock:
            row = self._contact_row(session_id)
            if not row or not self._code_matches(row, code):
                return None
            rows = self._db.execute(
                "SELECT id, ts, priority, note, patient_text FROM safeguarding_alerts "
                "WHERE session_id = ? AND contact_id = ? AND status = 'pending' ORDER BY ts DESC",
                (session_id, row[0]),
            ).fetchall()
        return [dict(zip(cols, r)) for r in rows]

    def acknowledge_safeguarding_alert(self, session_id: str, alert_id: int, code: str | None) -> bool:
        with self._lock:
            row = self._contact_row(session_id)
            if not row or not self._code_matches(row, code):
                return False
            self._db.execute(
                "UPDATE safeguarding_alerts SET status = 'acknowledged' "
                "WHERE id = ? AND session_id = ? AND contact_id = ?",
                (alert_id, session_id, row[0]),
            )
            self._db.commit()
        return True

    def _contact_row(self, session_id: str) -> tuple[str, bytes, bytes] | None:
        return self._db.execute(
            "SELECT contact_id, salt, code_hash FROM safeguarding_contact WHERE session_id = ?",
            (session_id,),
        ).fetchone()

    @staticmethod
    def _code_matches(row: tuple[str, bytes, bytes], code: str | None) -> bool:
        return bool(code) and hmac.compare_digest(_hash_code(code, row[1]), row[2])

    def _put(self, session_id: str, kind: str, data: Any) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO kv (session_id, kind, data) VALUES (?, ?, ?)",
                (session_id, kind, json.dumps(data, ensure_ascii=False)),
            )
            self._db.commit()

    def _get(self, session_id: str, kind: str) -> Any:
        with self._lock:
            row = self._db.execute(
                "SELECT data FROM kv WHERE session_id = ? AND kind = ?", (session_id, kind)
            ).fetchone()
        return json.loads(row[0]) if row else None
