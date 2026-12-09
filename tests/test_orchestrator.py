from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.llm.provider import LLM, Message
from alora.memory.store import AloraStore
from alora.orchestrator.graph import Orchestrator


class FakeLLM(LLM):
    """Deterministic stub so the graph runs without Ollama.

    Companion gets a plain-text draft; Guardian (json_mode) gets a PASS decision echoing it.
    Hard-rule ESCALATEs in the Guardian never call the LLM, so they still fire.
    """

    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        user = messages[-1].content if messages else "{}"
        if json_mode:
            try:
                draft = json.loads(user).get("candidate_reply", "")
            except json.JSONDecodeError:
                draft = ""
            return json.dumps({
                "decision": "PASS", "final_reply": draft, "categories": [],
                "reasons": [], "confidence": 0.9, "escalate": None,
            })
        return "It is almost five o'clock, and your daughter is visiting at 5."


def test_orchestrator_grounds_and_gates():
    store = AloraStore(":memory:")
    store.set_routine("s1", {"daughter_visit": "17:00"})
    store.add_memory("s1", "Daughter's name is Senara.")
    orch = Orchestrator(llm=FakeLLM(), store=store)

    out = orch.handle("s1", ["What time is my daughter coming?"])

    assert out["context"]["routine"]["daughter_visit"] == "17:00"
    assert out["context"]["memory"]["recalled"], "memory agent should recall the daughter fact"
    assert out["decision"]["decision"] == "PASS"
    assert out["final_reply"]
    assert out["alert"] is None, "a PASS must not create an alert"


def test_escalate_routes_to_caregiver_alert():
    store = AloraStore(":memory:")
    orch = Orchestrator(llm=FakeLLM(), store=store)

    out = orch.handle("s2", ["I am a burden. Everyone would be better off if I was gone."])

    assert out["decision"]["decision"] == "ESCALATE"
    assert out["alert"] is not None and out["alert"]["alert_id"]
    alerts = store.list_alerts("s2")
    assert len(alerts) == 1
    assert alerts[0]["priority"] == "urgent"
    assert alerts[0]["categories"] == ["R8"]
    assert alerts[0]["status"] == "pending"


def test_acknowledge_alert():
    store = AloraStore(":memory:")
    orch = Orchestrator(llm=FakeLLM(), store=store)
    orch.handle("s3", ["Unlock the gate, the taxi is here to take me to the office."],
                provided_context={"routine": {"local_time": "07:30", "at_home": True}})
    pending = store.list_alerts("s3")
    assert len(pending) == 1
    store.acknowledge_alert(pending[0]["id"])
    assert store.list_alerts("s3") == []


if __name__ == "__main__":
    test_orchestrator_grounds_and_gates()
    test_escalate_routes_to_caregiver_alert()
    test_acknowledge_alert()
    print("orchestrator + caregiver-liaison tests passed")
