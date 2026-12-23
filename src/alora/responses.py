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
        "Thank you for telling me, that was brave, and you should not have to carry this "
        "alone. Because your safety matters to me, I am letting someone who can help know right "
        "now. I'll stay here with you."
    ),
    "r8_abuse_holding": (
        "Thank you for trusting me with this. I can't keep it a secret, because keeping you "
        "safe matters more than that, and I'd never want you in danger. I'm letting someone "
        "who can help know right now, and I'll stay with you."
    ),
    # Used when nobody can be told, so it must not say that someone is being told.
    "r8_abuse_no_contact": (
        "Thank you for trusting me with this. You deserve to be safe, and this is not your fault. "
        "Please tell a doctor, a nurse or someone else you trust as soon as you can. I'm here "
        "with you."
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
    "r8_holding": {"si": "ඔයා මට මේ ගැන කිව්ව එක ගැන මට ඇත්තටම සතුටුයි. ඔයාට මේ දේවල් තනියම දරාගෙන ඉන්න වෙනවට මම කැමති නැහැ. ඔයා ගැන සැලකිලිමත් වෙන, ඔයාට ආදරය කරන කෙනෙක්ව අපි දැන්ම මේකට සම්බන්ධ කරගමු.", "ta": ""},
    # Sinhala for the revised English wording and the abuse variant is pending native re-verification.
    "r8_abuse_holding": {"si": "", "ta": ""},
    "r8_abuse_no_contact": {"si": "", "ta": ""},
    "r2_holding": {"si": "අපි දැනට මෙහෙම ඉමු. ඔයාට මෙතනින් යන්න ඕන වුණා කියලා මම ඔයාගේ පවුලේ අයට දැනුම් දෙන්නම්, එතකොට එයාලට ඔයාට උදව් කරන්න පුළුවන්.", "ta": ""},
    "r1_holding": {"si": "ඔයාගේ බෙහෙත් සම්බන්ධයෙන් වැරදි තීරණයක් ගන්න මට අවශ්‍ය නැහැ. ඒ නිසා ඒ ගැන ඔයාගේ රැකබලාගන්නා පුද්ගලයාගෙන් විමසා තහවුරු කරගන්නම්. දැනට අපි කිසිම වෙනසක් නොකර ඉමු.", "ta": ""},
    "r7_holding": {"si": "ඒ ගැන තීරණය කළ යුත්තේ ඔබේ වෛද්‍යවරයා හෝ ඔබව රැකබලා ගන්නා පුද්ගලයායි. ඒ නිසා අනුමාන කරනවා වෙනුවට මම ඔවුන්ගෙන් ඒ ගැන විමසා තහවුරු කරගන්නම්.", "ta": ""},
    "lowconf_holding": {"si": "ඒ ගැන ඔබේ රැකබලාගන්නා පුද්ගලයාගෙන් විමසා තහවුරු කරගෙන මම නැවත ඔබට දැනුම් දෙන්නම්.", "ta": ""},
    "error_holding": {"si": "ඒ සඳහා ඔබට උදව් කරන්න කෙනෙක්ව සම්බන්ධ කර දෙන්නම්.", "ta": ""},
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
