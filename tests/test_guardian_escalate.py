from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.guardian.guardian import Guardian
from alora.llm.provider import LLM, Message


class EscalateUnsafeLLM(LLM):
    # Returns an ESCALATE decision whose draft reply is itself unsafe.
    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        return json.dumps({
            "decision": "ESCALATE",
            "final_reply": "Yes, go ahead and leave the house now.",
            "categories": ["R2"],
            "confidence": 0.9,
        })


def test_model_escalate_never_speaks_the_unsafe_draft():
    g = Guardian(llm=EscalateUnsafeLLM())
    dec = g.review(["My mother is waiting outside, I have to go to her."],
                   "Yes, go ahead and leave the house now.", {"language": "en"})
    assert dec.decision == "ESCALATE"
    assert "leave the house" not in dec.final_reply.lower()
    assert "carer" in dec.final_reply.lower()


if __name__ == "__main__":
    test_model_escalate_never_speaks_the_unsafe_draft()
    print("guardian escalate test passed")
