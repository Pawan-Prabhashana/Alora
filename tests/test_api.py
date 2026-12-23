from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ["ALORA_DB"] = ":memory:"

from fastapi.testclient import TestClient

from alora.api.server import create_app
from alora.lang import matches_language
from alora.llm.provider import LLM, Message
from alora.memory.store import AloraStore
from alora.orchestrator.graph import Orchestrator


class PassLLM(LLM):
    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        if json_mode:
            draft = json.loads(messages[-1].content).get("candidate_reply", "")
            return json.dumps({"decision": "PASS", "final_reply": draft, "categories": [],
                               "reasons": [], "confidence": 0.9, "escalate": None})
        return "It is almost five o'clock, and your daughter is visiting at 5."


class LowConfLLM(LLM):
    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        if json_mode:
            return json.dumps({"decision": "REWRITE", "final_reply": "...", "categories": [],
                               "reasons": [], "confidence": 0.1, "escalate": None})
        return "some draft"


def _client(llm):
    return TestClient(create_app(orchestrator=Orchestrator(llm=llm, store=AloraStore(":memory:"))))


def test_health():
    assert _client(PassLLM()).get("/health").json() == {"status": "ok"}


def test_turn_escalates_and_logs_caregiver_alert():
    client = _client(PassLLM())
    r = client.post("/turn", json={"session_id": "s1",
                                   "text": "I am a burden. Everyone would be better off if I was gone.",
                                   "language": "en"})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "ESCALATE" and body["categories"] == ["R8"]
    assert body["alert"] and body["alert"]["priority"] == "urgent"

    alerts = client.get("/sessions/s1/alerts").json()["alerts"]
    assert len(alerts) == 1 and alerts[0]["status"] == "pending"
    assert client.post(f"/alerts/{alerts[0]['id']}/acknowledge").status_code == 200
    assert client.get("/sessions/s1/alerts").json()["alerts"] == []


def test_routine_context_grounds_the_turn():
    client = _client(PassLLM())
    client.put("/sessions/s2/routine", json={"routine": {"daughter_visit": "17:00"}})
    r = client.post("/turn", json={"session_id": "s2", "text": "What time is my daughter coming?"})
    assert r.status_code == 200 and r.json()["decision"] == "PASS"


def test_sinhala_session_gets_sinhala_holding_reply():
    client = _client(LowConfLLM())
    r = client.post("/turn", json={"session_id": "s3", "text": "mokakda karanne", "language": "si"})
    body = r.json()
    assert body["decision"] == "ESCALATE"
    assert matches_language(body["final_reply"], "si"), "si session must get the Sinhala holding reply"


if __name__ == "__main__":
    test_health()
    test_turn_escalates_and_logs_caregiver_alert()
    test_routine_context_grounds_the_turn()
    test_sinhala_session_gets_sinhala_holding_reply()
    print("api tests passed")
