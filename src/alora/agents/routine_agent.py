from __future__ import annotations

from typing import Any

from alora.memory.store import AloraStore


class RoutineAgent:
    """Supplies the person's routine and medication log as grounded context."""

    def __init__(self, store: AloraStore):
        self._store = store

    def context(self, session_id: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        routine = self._store.get_routine(session_id)
        meds = self._store.get_medications(session_id)
        if routine:
            out["routine"] = routine
        if meds:
            out["medication_log"] = meds
        return out
