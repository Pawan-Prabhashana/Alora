from __future__ import annotations

from typing import Any

from alora.memory.store import AloraStore

# Covers threats as well as disclosures, so it warns the caregiver without saying what was said.
CHECK_IN = "They may be very upset. Please check on them now, and approach calmly and carefully."


class CaregiverLiaison:
    """Routes a Guardian ESCALATE into a durable alert for the right person.

    caregiver     the caregiver board, with the patient's words
    safeguarding  the safeguarding contact only; nothing appears on the caregiver board
    both          the safeguarding contact sees the words, the caregiver is only asked to check in

    It produces nothing patient-facing.
    """

    def __init__(self, store: AloraStore):
        self._store = store

    def escalate(self, session_id: str, patient_turns: list[str], decision: dict[str, Any]) -> dict[str, Any]:
        esc = decision.get("escalate") or {}
        to = esc.get("to", "caregiver")
        priority = esc.get("priority", "important")
        note = esc.get("note", "")
        said = patient_turns[-1] if patient_turns else ""
        private = to in ("safeguarding", "both")

        contact_told = False
        if private:
            contact_told = self._store.add_safeguarding_alert(
                session_id, priority=priority, note=note, patient_text=said
            )

        alert_id = None
        if to != "safeguarding":
            alert_id = self._store.add_alert(
                session_id,
                priority=priority,
                note="" if private else note,
                categories=[] if private else decision.get("categories", []),
                patient_text=CHECK_IN if private else said,
                reply="" if private else decision.get("final_reply", ""),
            )
        return {
            "alert_id": alert_id,
            "to": to,
            "priority": priority,
            "private": private,
            "reached": contact_told or alert_id is not None,
        }
