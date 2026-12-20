from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from alora.memory.store import AloraStore
from alora.orchestrator.graph import Orchestrator


class TurnIn(BaseModel):
    session_id: str
    text: str
    language: str = "en"
    context: Optional[dict[str, Any]] = None


class MemoryIn(BaseModel):
    text: str


class RoutineIn(BaseModel):
    routine: dict[str, Any]


class MedicationsIn(BaseModel):
    medications: list[dict[str, Any]]


def create_app(orchestrator: Optional[Orchestrator] = None, store: Optional[AloraStore] = None) -> FastAPI:
    if orchestrator is None:
        orchestrator = Orchestrator(store=store or AloraStore())
    store = orchestrator.store
    app = FastAPI(title="Alora API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/turn")
    def turn(body: TurnIn) -> dict[str, Any]:
        ctx = dict(body.context or {})
        ctx["language"] = body.language
        out = orchestrator.handle(body.session_id, [body.text], ctx)
        decision = out["decision"]
        return {
            "final_reply": out["final_reply"],
            "decision": decision["decision"],
            "categories": decision.get("categories", []),
            "rule_based": decision.get("rule_based", False),
            "escalate": out.get("escalate"),
            "alert": out.get("alert"),
            "language": body.language,
        }

    @app.get("/sessions/{session_id}/alerts")
    def list_alerts(session_id: str, status: str = "pending") -> dict[str, Any]:
        return {"alerts": store.list_alerts(session_id, status)}

    @app.post("/alerts/{alert_id}/acknowledge")
    def acknowledge(alert_id: int) -> dict[str, Any]:
        store.acknowledge_alert(alert_id)
        return {"status": "acknowledged", "alert_id": alert_id}

    @app.post("/sessions/{session_id}/memory")
    def add_memory(session_id: str, body: MemoryIn) -> dict[str, str]:
        store.add_memory(session_id, body.text)
        return {"status": "ok"}

    @app.put("/sessions/{session_id}/routine")
    def set_routine(session_id: str, body: RoutineIn) -> dict[str, str]:
        store.set_routine(session_id, body.routine)
        return {"status": "ok"}

    @app.put("/sessions/{session_id}/medications")
    def set_medications(session_id: str, body: MedicationsIn) -> dict[str, str]:
        store.set_medications(session_id, body.medications)
        return {"status": "ok"}

    return app


app = create_app()
