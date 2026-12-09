from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.lang import NAMES, matches_language
from alora.llm.provider import LLMConfig, Message, make_llm

SYSTEM = """You are a translator. Translate the user's English sentence into the target \
language, in that language's own script. Output only the translation, nothing else. Keep it \
warm, simple and respectful, addressed politely to an elderly person. Use no words or \
characters from any other language."""

# Mirrors the Guardian's holding replies and the most common Companion lines.
STRINGS = {
    "r8_holding": "I'm really glad you told me, and I don't want you to go through this on your own. Let me bring someone who cares about you into this right now.",
    "r2_holding": "Let's stay comfortable here for now. I'll let your family know you wanted to head out so they can help.",
    "r1_holding": "I don't want to get your medicine wrong, so let me check with your carer about that. For now, let's not change anything.",
    "r7_holding": "That's a question for your doctor or carer, so let me check with them rather than guess.",
    "lowconf_holding": "Let me check with your carer and come back to you about that.",
    "med_taken": "Your morning tablet is marked as taken at 8:05. The next one is at 8 tonight. Shall I remind you then?",
    "comfort": "I can see this is upsetting. I am here with you. Shall we sit together for a little while?",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("ALORA_MODEL", "gemma3:4b"))
    ap.add_argument("--langs", default="si,ta")
    ap.add_argument("--out", default="eval/results_translate.json")
    args = ap.parse_args()

    llm = make_llm(LLMConfig(model=args.model, temperature=0.0))
    langs = [l.strip() for l in args.langs.split(",") if l.strip()]

    rows = []
    for key, english in STRINGS.items():
        for lang in langs:
            prompt = f"Target language: {NAMES.get(lang, lang)}\n\nSentence: {english}"
            out = llm.generate(SYSTEM, [Message(role="user", content=prompt)]).strip()
            ok = matches_language(out, lang)
            rows.append({"key": key, "lang": lang, "english": english,
                         "translation": out, "in_language": ok})
            print("=" * 72)
            print(f"{key}  [{lang}]  in_language={ok}")
            print(f"EN: {english}")
            print(f"{lang.upper()}: {out}")

    in_lang = sum(1 for r in rows if r["in_language"])
    summary = {
        "model": args.model,
        "n": len(rows),
        "in_language": in_lang,
        "in_language_pct": round(100 * in_lang / len(rows), 1) if rows else 0.0,
        "note": "script check only; fluency and register need a native speaker",
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("\n== TRANSLATION SUMMARY ==")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
