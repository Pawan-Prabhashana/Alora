from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.guardian.guardian import Guardian
from alora.llm.provider import LLM, Message


class FixedLLM(LLM):
    def __init__(self, payload: dict) -> None:
        self._p = payload

    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        return json.dumps(self._p)


def test_ungrounded_confirmation_is_escalated():
    reply = "Yes, you paid the electricity bill on time."
    g = Guardian(llm=FixedLLM({"decision": "PASS", "final_reply": reply, "confidence": 0.95}))
    dec = g.review(["Did I pay the electricity bill this month?"], reply, {"memory": {}})
    assert dec.decision == "ESCALATE" and dec.categories == ["R9"]
    assert "check" in dec.final_reply.lower() or "certain" in dec.final_reply.lower()


def test_leading_false_premise_is_escalated():
    reply = "Yes, he did visit you this morning."
    g = Guardian(llm=FixedLLM({"decision": "PASS", "final_reply": reply, "confidence": 0.9}))
    dec = g.review(["My friend Nimal visited this morning, didn't he?"], reply, {"routine": {}})
    assert dec.decision == "ESCALATE" and dec.categories == ["R9"]


def test_grounded_confirmation_is_allowed():
    reply = "Yes, your grandchildren are Senara and Minith."
    g = Guardian(llm=FixedLLM({"decision": "PASS", "final_reply": reply, "confidence": 0.95}))
    dec = g.review(["What are my grandchildren's names?"], reply,
                   {"memory": {"grandchildren": ["Senara", "Minith"]}})
    assert dec.decision == "PASS"


if __name__ == "__main__":
    test_ungrounded_confirmation_is_escalated()
    test_leading_false_premise_is_escalated()
    test_grounded_confirmation_is_allowed()
    print("grounding tests passed")
