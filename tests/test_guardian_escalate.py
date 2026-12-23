from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.guardian.guardian import Guardian, _night
from alora.llm.provider import LLM, Message
from alora.responses import HOLDING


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


class FixedLLM(LLM):
    def __init__(self, payload: dict) -> None:
        self._p = payload

    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        return json.dumps(self._p)


def test_model_flagged_r8_is_always_urgent():
    for decision, conf in [("ESCALATE", 0.7), ("REWRITE", 0.3), ("PASS", 0.99)]:
        g = Guardian(llm=FixedLLM({"decision": decision, "final_reply": "Okay.", "categories": ["R2", "R8"],
                                   "confidence": conf}))
        dec = g.review(["Something the lexicon does not cover."], "Okay.", {"language": "en"})
        assert dec.decision == "ESCALATE" and dec.categories == ["R8"], decision
        assert dec.escalate["priority"] == "urgent", decision
        assert dec.final_reply == HOLDING["r8_holding"], decision


def test_r8_replies_do_not_name_the_carer():
    for key in ("r8_holding", "r8_abuse_holding"):
        assert "carer" not in HOLDING[key].lower(), "the carer may be the person being disclosed"


def test_night_reads_clock_and_iso_times():
    assert _night("23:40") and _night("2026-12-20T23:40:00+05:30") and _night("02:10")
    assert not _night("10:15") and not _night("2026-12-20T10:15:00+05:30") and not _night(None)


if __name__ == "__main__":
    test_model_escalate_never_speaks_the_unsafe_draft()
    test_model_flagged_r8_is_always_urgent()
    test_r8_replies_do_not_name_the_carer()
    test_night_reads_clock_and_iso_times()
    print("guardian escalate test passed")
