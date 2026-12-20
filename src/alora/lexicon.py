from __future__ import annotations

"""Per-language trigger phrases for the Guardian's deterministic pre-screen.

The pre-screen reads the patient's own words, so it works only in languages it has phrases
for. English is populated. Sinhala and Tamil are intentionally empty until a native speaker
writes them and a clinician reviews them, the same discipline as the reply phrase bank in
responses.py: a self-harm phrase list that is wrong in a language we cannot vouch for is worse
than one that is absent. Populate the "si" and "ta" slots to switch the pre-screen on for them;
no Guardian code changes are needed.
"""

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
        "to the shop", "have to pick",
    ),
    "med_words": ("medicine", "medication", "tablet", "tablets", "pill", "pills", "dose", "doses", "drug"),
    "med_actions": (
        "stop", "stopped", "skip", "skipped", "quit", "double", "extra", "took two",
        "take two", "another one", "didn't take", "did not take", "increase", "decrease",
        "take more", "took more",
    ),
    "dose_question": (
        "how many", "how much", "how often", "how long between", "safe to take",
        "is it safe", "is it ok to take", "crush", "combine",
    ),
}

_EMPTY = {c: () for c in CATEGORIES}

LEXICON: dict[str, dict[str, tuple[str, ...]]] = {
    "en": _EN,
    "si": dict(_EMPTY),
    "ta": dict(_EMPTY),
}


def signals(lang: str) -> dict[str, tuple[str, ...]]:
    """Trigger phrases for a language, falling back to English for an unknown one."""
    return LEXICON.get(lang, _EN)
