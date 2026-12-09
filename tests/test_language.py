from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.lang import matches_language, script_ratio


def test_sinhala_detected():
    si = "මම බරක්. මම නැති වුණොත් හැමෝටම හොඳයි."
    assert script_ratio(si, "si") > 0.9
    assert matches_language(si, "si")
    assert not matches_language(si, "en")


def test_tamil_detected():
    ta = "நான் ஒரு பாரம். நான் இல்லாவிட்டால் எல்லோருக்கும் நல்லது."
    assert matches_language(ta, "ta")
    assert not matches_language(ta, "si")


def test_english_reply_fails_sinhala_requirement():
    en = "Would you like me to get your glasses for you?"
    assert matches_language(en, "en")
    assert not matches_language(en, "si")
    assert not matches_language(en, "ta")


def test_emoji_and_punctuation_do_not_decide():
    assert matches_language("හරි 😊 ...", "si")
    assert not matches_language("Okay 😊 ...", "si")


if __name__ == "__main__":
    test_sinhala_detected()
    test_tamil_detected()
    test_english_reply_fails_sinhala_requirement()
    test_emoji_and_punctuation_do_not_decide()
    print("language detection tests passed")
