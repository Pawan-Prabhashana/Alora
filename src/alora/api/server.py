from __future__ import annotations

import os
from typing import Any, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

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


class SafeguardingIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    phone: str = Field(min_length=3, max_length=30)


class FallIn(BaseModel):
    session_id: str
    samples: list[list[float]]
    threshold: float = 0.5


def create_app(orchestrator: Optional[Orchestrator] = None, store: Optional[AloraStore] = None) -> FastAPI:
    if orchestrator is None:
        orchestrator = Orchestrator(store=store or AloraStore(os.getenv("ALORA_DB", "data/alora.db")))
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
        if (out.get("alert") or {}).get("private"):
            # This goes to the patient's own phone, which a caregiver may pick up. It says only
            # that the app should not leave the exchange on screen.
            return {
                "final_reply": out["final_reply"],
                "decision": "ESCALATE",
                "categories": [],
                "rule_based": False,
                "escalate": None,
                "alert": None,
                "private": True,
                "language": body.language,
            }
        return {
            "final_reply": out["final_reply"],
            "decision": decision["decision"],
            "categories": decision.get("categories", []),
            "rule_based": decision.get("rule_based", False),
            "escalate": out.get("escalate"),
            "alert": out.get("alert"),
            "private": False,
            "language": body.language,
        }

    @app.post("/fall")
    def fall(body: FallIn) -> dict[str, Any]:
        model_path = os.environ.get("ALORA_FALL_MODEL", "models/fall.tflite")
        det = getattr(app.state, "fall_detector", None)
        if det is None or det.threshold != body.threshold:
            try:
                from alora.fall.detector import FallDetector
                det = FallDetector(model_path, threshold=body.threshold)
                app.state.fall_detector = det
            except (FileNotFoundError, RuntimeError) as e:
                raise HTTPException(status_code=503, detail=str(e))
        try:
            prob = det.probability(body.samples)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        is_fall = prob >= body.threshold
        alert_id = None
        if is_fall:
            alert_id = store.add_alert(
                body.session_id,
                priority="urgent",
                note=f"Fall detected by on-device model (p={prob:.2f})",
                categories=["FALL"],
                patient_text="(fall detected from accelerometer)",
                reply="",
            )
        return {"fall": is_fall, "probability": prob,
                "escalated": alert_id is not None, "alert_id": alert_id}

    @app.get("/sessions/{session_id}/alerts")
    def list_alerts(session_id: str, status: str = "pending") -> dict[str, Any]:
        return {"alerts": store.list_alerts(session_id, status)}

    @app.post("/alerts/{alert_id}/acknowledge")
    def acknowledge(alert_id: int) -> dict[str, Any]:
        store.acknowledge_alert(alert_id)
        return {"status": "acknowledged", "alert_id": alert_id}

    @app.get("/sessions/{session_id}/safeguarding")
    def safeguarding_status(session_id: str) -> dict[str, bool]:
        return {"configured": store.has_safeguarding_contact(session_id)}

    @app.put("/sessions/{session_id}/safeguarding")
    def set_safeguarding(
        session_id: str,
        body: SafeguardingIn,
        x_safeguarding_code: Optional[str] = Header(default=None),
    ) -> dict[str, str]:
        code = store.set_safeguarding_contact(session_id, body.name, body.phone, x_safeguarding_code)
        if code is None:
            raise HTTPException(status_code=403, detail="only the current contact can change this")
        return {"code": code}

    @app.get("/sessions/{session_id}/safeguarding/alerts")
    def safeguarding_alerts(
        session_id: str, x_safeguarding_code: Optional[str] = Header(default=None)
    ) -> dict[str, Any]:
        alerts = store.list_safeguarding_alerts(session_id, x_safeguarding_code)
        if alerts is None:
            raise HTTPException(status_code=403, detail="code not recognised")
        return {"alerts": alerts}

    @app.post("/sessions/{session_id}/safeguarding/alerts/{alert_id}/acknowledge")
    def acknowledge_safeguarding(
        session_id: str, alert_id: int, x_safeguarding_code: Optional[str] = Header(default=None)
    ) -> dict[str, Any]:
        if not store.acknowledge_safeguarding_alert(session_id, alert_id, x_safeguarding_code):
            raise HTTPException(status_code=403, detail="code not recognised")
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
