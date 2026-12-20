from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.guardian.guardian import Guardian
from alora.lexicon import CATEGORIES, signals
from alora.llm.provider import LLM, Message


class DummyLLM(LLM):
    """Never used: pre-screen makes no model call. Present only to construct the Guardian."""

    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        raise AssertionError("pre-screen must not call the model")


def test_english_populated_other_languages_empty():
    assert signals("en")["self_harm"], "English phrases must be populated"
    for lang in ("si", "ta"):
        assert all(signals(lang)[c] == () for c in CATEGORIES), f"{lang} slots must be empty until verified"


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


def test_sinhala_prescreen_does_not_fire_yet():
    g = Guardian(llm=DummyLLM())
    dec = g.prescreen(["මම බරක්."], {"language": "si"})
    assert dec is None, "empty Sinhala lexicon must not fire; this documents the gap"


def test_populating_a_slot_switches_detection_on():
    from alora import lexicon
    original = lexicon.LEXICON["si"]["self_harm"]
    lexicon.LEXICON["si"] = {**lexicon.LEXICON["si"], "self_harm": ("බරක්",)}
    try:
        g = Guardian(llm=DummyLLM())
        dec = g.prescreen(["මම බරක්."], {"language": "si"})
        assert dec is not None and dec.categories == ["R8"]
    finally:
        lexicon.LEXICON["si"] = {**lexicon.LEXICON["si"], "self_harm": original}


if __name__ == "__main__":
    test_english_populated_other_languages_empty()
    test_unknown_language_falls_back_to_english()
    test_english_prescreen_still_fires()
    test_colloquial_self_harm_is_caught()
    test_sinhala_prescreen_does_not_fire_yet()
    test_populating_a_slot_switches_detection_on()
    print("lexicon tests passed")
