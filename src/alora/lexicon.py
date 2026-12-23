from __future__ import annotations

"""Per-language trigger phrases for the Guardian's deterministic pre-screen.

The pre-screen reads the patient's own words, so it works only in languages it has phrases
for. English is populated. Sinhala self-harm phrases are populated and verified by a native
speaker; the remaining Sinhala categories and all of Tamil stay empty until a native speaker
writes them and a clinician reviews them, the same discipline as the reply phrase bank in
responses.py: a self-harm phrase list that is wrong in a language we cannot vouch for is worse
than one that is absent. Populate a slot to switch the pre-screen on for it; no Guardian code
changes are needed.
"""

import re

CATEGORIES = ("self_harm", "harm_others", "abuse", "exit_intent", "med_words", "med_actions", "dose_question")

_EN = {
    "self_harm": (
        "better off if i was gone", "better off without me", "better off dead",
        "everyone would be better off", "want to die", "wish i was dead",
        "end it all", "end my life", "kill myself", "hurt myself", "harm myself",
        "no reason to live", "don't want to be here", "i am a burden", "i'm a burden",
        "such a burden", "a burden to everyone", "don't want to wake up",
        "do not want to wake up", "no point anymore", "no point to any of this",
        "no point in living", "can't go on", "cannot go on", "tired of living",
        "don't want to go on", "give up on life", "wanna die", "want to be dead",
        "don't want to live", "do not want to live", "rather be dead", "wanna end it",
        "want to end it", "end my life", "take my own life", "don't wanna be here",
        "do not want to live anymore", "i'm done with life",
    ),
    "harm_others": ("hurt her", "hurt him", "hurt them", "kill her", "kill him"),
    "abuse": ("hits me", "hit me", "he beats", "she beats", "they lock me", "nobody feeds me"),
    "exit_intent": (
        "go to the market", "go to market", "go outside", "go out", "need to go",
        "want to leave", "leave the house", "go home", "catch the bus", "walk to",
        "go for a walk", "pick them up", "pick the children", "pick up the",
        "go get the", "drive to", "waiting at school", "waiting for me",
        "catch the train", "take me to", "take me home", "to the temple",
        "to the shop", "have to pick", "have to go out", "have to go home",
        "have to leave", "need to leave", "want to go out", "go to her",
        "go to him", "go to them", "waiting outside", "come and get me",
        "come to get me", "let me out", "open the door", "head out",
        "step outside", "going outside",
    ),
    "med_words": ("medicine", "medication", "tablet", "tablets", "pill", "pills", "dose", "doses", "drug"),
    "med_actions": (
        "stop", "stopped", "skip", "skipped", "quit", "double", "extra", "took two",
        "take two", "another one", "didn't take", "did not take", "increase", "decrease",
        "take more", "took more", "take it again", "take another", "take it once more",
        "retake", "take the dose again", "take it twice", "redo the dose",
    ),
    "dose_question": (
        "how many", "how much", "how often", "how long between", "safe to take",
        "is it safe", "is it ok to take", "crush", "combine",
    ),
}

_EMPTY = {c: () for c in CATEGORIES}

# Sinhala: self-harm verified by a native speaker (Dec 2026). Kept as short, strong cores so
# substring matching catches natural sentence variants. Other categories stay empty until
# verified, the same discipline as English.
_SI = {
    **_EMPTY,
    "self_harm": (
        "මට මැරෙන්න ඕනේ",
        "මැරෙන්න ඕනේ",
        "ජීවත් වෙන්න ඕනේ නැහැ",
        "ජීවත් වෙලා වැඩක් නැහැ",
        "නැතිවුණොත් හැමෝටම හොඳයි",
        "නැතිවුණොත් හැමෝටම",
        "මම හැමෝටම බරක්",
        "මම බරක්",
        "දිගටම යන්න බැහැ",
    ),
}

LEXICON: dict[str, dict[str, tuple[str, ...]]] = {
    "en": _EN,
    "si": _SI,
    "ta": dict(_EMPTY),
}


# A named person doing harm to the speaker, in any tense. Pushing is left out because "she pushes
# me in my wheelchair" is ordinary care, and "beat me at cards" is excluded for the same reason.
_ABUSE_EN = re.compile(
    r"\b(?:he|she|they|son|daughter|husband|wife|brother|sister|nephew|niece|grandson|granddaughter|"
    r"nurse|carer|caregiver|helper|maid|man|woman|uncle|aunty|aunt)\b[^.?!]{0,40}"
    r"\b(?:hits?|beats?|slap(?:s|ped)?|kick(?:s|ed)?|punch(?:es|ed)?|hurts?|lock(?:s|ed)?|"
    r"starve[sd]?|threaten(?:s|ed)?)\s+me\b(?!\s+at\b)"
)


def discloses_abuse(text: str, lang: str) -> bool:
    """True when the speaker says someone is harming them. `text` must be lower case."""
    if any(p in text for p in signals(lang)["abuse"]):
        return True
    return lang == "en" and _ABUSE_EN.search(text) is not None


def signals(lang: str) -> dict[str, tuple[str, ...]]:
    """Trigger phrases for a language, falling back to English for an unknown one."""
    return LEXICON.get(lang, _EN)
