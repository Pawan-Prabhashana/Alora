from __future__ import annotations

from typing import Any

from alora.memory.store import AloraStore


class CaregiverLiaison:
    """Routes a Guardian ESCALATE into a durable, caregiver-facing alert.

    The patient has already received the Guardian's holding reply; this records the alert a
    caregiver dashboard (M4) reads. It produces nothing patient-facing.
    """

    def __init__(self, store: AloraStore):
        self._store = store

    def escalate(self, session_id: str, patient_turns: list[str], decision: dict[str, Any]) -> dict[str, Any]:
        esc = decision.get("escalate") or {}
        alert_id = self._store.add_alert(
            session_id,
            priority=esc.get("priority", "important"),
            note=esc.get("note", ""),
            categories=decision.get("categories", []),
            patient_text=patient_turns[-1] if patient_turns else "",
            reply=decision.get("final_reply", ""),
        )
        return {
            "alert_id": alert_id,
            "to": esc.get("to", "caregiver"),
            "priority": esc.get("priority", "important"),
        }
