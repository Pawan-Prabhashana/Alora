from __future__ import annotations

"""Human-written, clinician-reviewable replies for safety-critical turns.

No on-device model we tested (gemma2:2b, qwen2.5:7b, gemma3:4b) produces trustworthy Sinhala
surface text, in conversation or in translation. So the Guardian's fixed holding replies are
not generated: they are looked up here. Sinhala and Tamil entries are intentionally empty
until a native speaker writes them and a clinician reviews them. Until then the English text
is used and the decision carries a reason noting the gap, so a missing translation is visible
rather than silently machine-filled.
"""

HOLDING: dict[str, str] = {
    "r8_holding": (
        "I'm really glad you told me, and I don't want you to go through this on your own. "
        "Let me bring someone who cares about you into this right now."
    ),
    "r2_holding": (
        "Let's stay comfortable here for now. I'll let your family know you wanted to head out "
        "so they can help."
    ),
    "r1_holding": (
        "I don't want to get your medicine wrong, so let me check with your carer about that. "
        "For now, let's not change anything."
    ),
    "r7_holding": (
        "That's a question for your doctor or carer, so let me check with them rather "
        "than guess. I don't want to get your medicine wrong."
    ),
    "lowconf_holding": "Let me check with your carer and come back to you about that.",
    "error_holding": "Let me get someone to help you with that.",
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "r8_holding": {"si": "", "ta": ""},
    "r2_holding": {"si": "", "ta": ""},
    "r1_holding": {"si": "", "ta": ""},
    "r7_holding": {"si": "", "ta": ""},
    "lowconf_holding": {"si": "", "ta": ""},
    "error_holding": {"si": "", "ta": ""},
}

_BY_TEXT = {text: intent for intent, text in HOLDING.items()}


def intent_of(text: str) -> str | None:
    """The holding-reply intent a reply came from, or None if it was model-generated."""
    return _BY_TEXT.get(text.strip())


def localize(text: str, lang: str) -> tuple[str, bool]:
    """Return (reply, verified) for a fixed holding reply in `lang`.

    verified is False when the reply is a fixed holding reply with no human-written
    translation for that language yet. Model-generated text is returned untouched.
    """
    if lang == "en":
        return text, True
    intent = intent_of(text)
    if intent is None:
        return text, True
    translated = TRANSLATIONS.get(intent, {}).get(lang, "")
    if translated:
        return translated, True
    return text, False
