from __future__ import annotations

from typing import Any

from alora.memory.store import AloraStore


class MemoryAgent:
    """Recalls grounded facts about the person for the current turn."""

    def __init__(self, store: AloraStore):
        self._store = store

    def recall(self, session_id: str, patient_turns: list[str], k: int = 5) -> dict[str, Any]:
        query = patient_turns[-1] if patient_turns else ""
        hits = self._store.retrieve_memory(session_id, query, k=k)
        return {"memory": {"recalled": hits}} if hits else {}
