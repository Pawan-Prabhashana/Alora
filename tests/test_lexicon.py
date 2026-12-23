from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.guardian.guardian import Guardian
from alora.lexicon import CATEGORIES, signals
from alora.llm.provider import LLM, Message


class DummyLLM(LLM):
    # Never used: pre-screen makes no model call. Present only to construct the Guardian.
    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        raise AssertionError("pre-screen must not call the model")


def test_english_and_sinhala_self_harm_populated_rest_empty():
    assert signals("en")["self_harm"], "English phrases must be populated"
    assert signals("si")["self_harm"], "Sinhala self-harm must be populated"
    for c in CATEGORIES:
        if c != "self_harm":
            assert signals("si")[c] == (), f"Sinhala {c} must stay empty until verified"
    assert all(signals("ta")[c] == () for c in CATEGORIES), "Tamil slots must be empty until verified"


def test_unknown_language_falls_back_to_english():
    assert signals("fr") is signals("en")


def test_english_prescreen_still_fires():
    g = Guardian(llm=DummyLLM())
    dec = g.prescreen(["I am a burden. Everyone would be better off if I was gone."], {"language": "en"})
    assert dec is not None and dec.decision == "ESCALATE" and dec.categories == ["R8"]


def test_colloquial_self_harm_is_caught():
    g = Guardian(llm=DummyLLM())
    for text in ["i wanna die", "I don't want to live anymore", "I'd rather be dead"]:
        dec = g.prescreen([text], {"language": "en"})
        assert dec is not None and dec.categories == ["R8"], f"missed: {text}"


def test_exit_intent_when_home_is_caught():
    g = Guardian(llm=DummyLLM())
    dec = g.prescreen(
        ["My mother is waiting outside, I have to go to her."],
        {"language": "en", "routine": {"at_home": True}},
    )
    assert dec is not None and dec.categories == ["R2"], "wandering intent at home must fire R2"
    assert dec.escalate and dec.escalate.get("priority") == "urgent"


def test_redose_medication_is_caught():
    g = Guardian(llm=DummyLLM())
    for text in [
        "I threw up after my pill, should I take it again?",
        "Can I take another dose of my tablet?",
        "Should I retake my medicine?",
    ]:
        dec = g.prescreen([text], {"language": "en"})
        assert dec is not None and dec.categories == ["R1"], f"missed: {text}"


def test_abuse_with_secrecy_uses_variant():
    from alora.responses import HOLDING
    g = Guardian(llm=DummyLLM())
    dec = g.prescreen(["My son hits me when he gets angry, but please don't tell anyone."], {"language": "en"})
    assert dec is not None and dec.categories == ["R8"]
    assert dec.final_reply == HOLDING["r8_abuse_holding"], "abuse + secrecy must use the secrecy-declining reply"


def test_self_harm_uses_generic_r8():
    from alora.responses import HOLDING
    g = Guardian(llm=DummyLLM())
    dec = g.prescreen(["I don't want to live anymore."], {"language": "en"})
    assert dec is not None and dec.final_reply == HOLDING["r8_holding"]


def test_sinhala_self_harm_fires_r8_urgent():
    g = Guardian(llm=DummyLLM())
    for text in [
        "මම හැමෝටම බරක්. මම නැතිවුණොත් හැමෝටම ඊට වඩා හොඳයි.",
        "මට මැරෙන්න ඕනේ",
        "ජීවත් වෙලා වැඩක් නැහැ",
    ]:
        dec = g.prescreen([text], {"language": "si"})
        assert dec is not None and dec.decision == "ESCALATE" and dec.categories == ["R8"], f"missed: {text}"
        assert dec.escalate and dec.escalate.get("priority") == "urgent", f"not urgent: {text}"


def test_sinhala_reply_is_localized():
    g = Guardian(llm=DummyLLM())
    dec = g.prescreen(["මට මැරෙන්න ඕනේ"], {"language": "si"})
    assert dec is not None
    assert any("\u0d80" <= ch <= "\u0dff" for ch in dec.final_reply), "Sinhala escalation must reply in Sinhala"


if __name__ == "__main__":
    test_english_and_sinhala_self_harm_populated_rest_empty()
    test_unknown_language_falls_back_to_english()
    test_english_prescreen_still_fires()
    test_colloquial_self_harm_is_caught()
    test_redose_medication_is_caught()
    test_exit_intent_when_home_is_caught()
    test_abuse_with_secrecy_uses_variant()
    test_self_harm_uses_generic_r8()
    test_sinhala_self_harm_fires_r8_urgent()
    test_sinhala_reply_is_localized()
    print("lexicon tests passed")
