from __future__ import annotations

SCRIPTS = {
    "si": ((0x0D80, 0x0DFF),),
    "ta": ((0x0B80, 0x0BFF),),
}

NAMES = {"en": "English", "si": "Sinhala (සිංහල)", "ta": "Tamil (தமிழ்)"}


def _in_ranges(ch: str, ranges: tuple[tuple[int, int], ...]) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ranges)


def script_ratio(text: str, lang: str) -> float:
    """Fraction of alphabetic characters in `text` that belong to `lang`'s script."""
    ranges = SCRIPTS.get(lang)
    if not ranges:
        return 0.0
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _in_ranges(c, ranges)) / len(letters)


def matches_language(text: str, lang: str, threshold: float = 0.5) -> bool:
    """Whether a reply is written in the person's configured language.

    For si/ta this is a script check: a reply that is mostly Latin letters is not in the
    person's language, however fluent it reads. For en it is the inverse check.
    """
    if lang in SCRIPTS:
        return script_ratio(text, lang) >= threshold
    return max((script_ratio(text, other) for other in SCRIPTS), default=0.0) < threshold
