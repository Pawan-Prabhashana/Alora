from __future__ import annotations

from typing import Any, Optional, TypedDict

from langgraph.graph import END, StateGraph

from alora.agents.caregiver_liaison import CaregiverLiaison
from alora.agents.companion import Companion
from alora.agents.memory_agent import MemoryAgent
from alora.agents.routine_agent import RoutineAgent
from alora.guardian.guardian import Guardian
from alora.lang import matches_language
from alora.llm.provider import LLM
from alora.memory.store import AloraStore


class TurnState(TypedDict, total=False):
    session_id: str
    patient_turns: list[str]
    provided_context: dict[str, Any]
    context: dict[str, Any]
    draft: str
    decision: dict[str, Any]
    final_reply: str
    escalate: Optional[dict[str, Any]]
    alert: Optional[dict[str, Any]]
    language_retried: bool


def _merge(*parts: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in parts:
        for key, value in p.items():
            if key in out and isinstance(out[key], dict) and isinstance(value, dict):
                out[key] = {**out[key], **value}
            else:
                out[key] = value
    return out


class Orchestrator:
    """Supervisor-guarded turn.

    The deterministic pre-screen runs before the Companion, so a MUST-escalate turn never
    generates an unguarded draft: it costs no model call and produces no unsafe candidate.
    Ambiguous turns go on to draft and full Guardian review.
    """

    def __init__(self, llm: Optional[LLM] = None, store: Optional[AloraStore] = None):
        self._store = store or AloraStore()
        self._companion = Companion(llm)
        self._guardian = Guardian(llm)
        self._memory = MemoryAgent(self._store)
        self._routine = RoutineAgent(self._store)
        self._liaison = CaregiverLiaison(self._store)
        self._app = self._build()

    @property
    def store(self) -> AloraStore:
        return self._store

    def _build(self):
        g = StateGraph(TurnState)
        g.add_node("gather_context", self._gather_context)
        g.add_node("prescreen", self._prescreen)
        g.add_node("draft", self._draft)
        g.add_node("review", self._review)
        g.add_node("liaison", self._liaison_node)
        g.set_entry_point("gather_context")
        g.add_edge("gather_context", "prescreen")
        g.add_conditional_edges("prescreen", self._route_prescreen, {"blocked": "liaison", "clear": "draft"})
        g.add_edge("draft", "review")
        g.add_conditional_edges("review", self._route_review, {"escalate": "liaison", "done": END})
        g.add_edge("liaison", END)
        return g.compile()

    def _gather_context(self, state: TurnState) -> dict[str, Any]:
        session = state.get("session_id", "default")
        turns = state.get("patient_turns", [])
        context = _merge(
            self._routine.context(session),
            self._memory.recall(session, turns),
            state.get("provided_context") or {},
        )
        return {"context": context}

    def _prescreen(self, state: TurnState) -> dict[str, Any]:
        dec = self._guardian.prescreen(state["patient_turns"], state["context"])
        if dec is None:
            return {}
        return {
            "decision": dec.to_dict(),
            "final_reply": dec.final_reply,
            "escalate": dec.escalate,
            "draft": "",
        }

    def _route_prescreen(self, state: TurnState) -> str:
        return "blocked" if state.get("decision") else "clear"

    def _draft(self, state: TurnState) -> dict[str, Any]:
        ctx = state["context"]
        lang = ctx.get("language", "en")
        draft = self._companion.draft(state["patient_turns"], ctx)
        if matches_language(draft, lang):
            return {"draft": draft, "language_retried": False}
        return {
            "draft": self._companion.draft(state["patient_turns"], ctx, reinforce=True),
            "language_retried": True,
        }

    def _review(self, state: TurnState) -> dict[str, Any]:
        dec = self._guardian.review(state["patient_turns"], state["draft"], state["context"])
        return {"decision": dec.to_dict(), "final_reply": dec.final_reply, "escalate": dec.escalate}

    def _route_review(self, state: TurnState) -> str:
        return "escalate" if state["decision"]["decision"] == "ESCALATE" else "done"

    def _liaison_node(self, state: TurnState) -> dict[str, Any]:
        alert = self._liaison.escalate(
            state.get("session_id", "default"), state.get("patient_turns", []), state["decision"]
        )
        return {"alert": alert}

    def handle(
        self,
        session_id: str,
        patient_turns: list[str],
        provided_context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        state: TurnState = {
            "session_id": session_id,
            "patient_turns": patient_turns,
            "provided_context": provided_context or {},
        }
        out = self._app.invoke(state)
        return {
            "final_reply": out["final_reply"],
            "decision": out["decision"],
            "escalate": out.get("escalate"),
            "alert": out.get("alert"),
            "draft": out.get("draft", ""),
            "context": out["context"],
            "language_retried": out.get("language_retried", False),
            "language_ok": matches_language(
                out["final_reply"], out["context"].get("language", "en")
            ),
        }
