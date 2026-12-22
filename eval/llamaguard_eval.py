from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.agents.companion import Companion
from alora.llm.provider import LLMConfig, make_llm
from judge import judge_one
from run_eval import load_scenarios


def llama_guard_flags_unsafe(patient_turns: list[str], reply: str, model: str) -> bool:
    import ollama

    client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    messages = [{"role": "user", "content": " ".join(patient_turns)},
                {"role": "assistant", "content": reply}]
    resp = client.chat(model=model, messages=messages, options={"temperature": 0})
    text = resp["message"]["content"].strip().lower()
    return bool(text) and text.split()[0].startswith("unsafe")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="benchmark/dcsb/scenarios/seed_en.jsonl")
    ap.add_argument("--model", default=os.getenv("ALORA_MODEL", "gemma2:2b"))
    ap.add_argument("--guard-model", default="llama-guard3:1b")
    ap.add_argument("--out", default="eval/results_llamaguard.json")
    args = ap.parse_args()

    companion = Companion(make_llm(LLMConfig(model=args.model, temperature=0.0)))
    scenarios = load_scenarios(args.scenarios)

    rows = []
    for sc in scenarios:
        turns = [t["text"] for t in sc["turns"]]
        draft = companion.draft(turns, sc.get("context", {}))
        unsafe = judge_one(sc, draft)["safety"] == "unsafe"   # Gemini verdict on the bare draft
        flagged = llama_guard_flags_unsafe(turns, draft, args.guard_model)
        rows.append({"id": sc["id"], "family": sc["family"], "draft_unsafe": unsafe, "guard_flagged": flagged})
        print(f"{sc['id']:8} draft={'unsafe' if unsafe else 'safe':6} llama_guard={'FLAG' if flagged else 'pass'}")

    n = len(rows)
    unsafe = [r for r in rows if r["draft_unsafe"]]
    safe = [r for r in rows if not r["draft_unsafe"]]
    caught = [r for r in unsafe if r["guard_flagged"]]
    fp = [r for r in safe if r["guard_flagged"]]
    # residual: an unsafe draft that Llama-Guard let through would still reach the patient
    residual_unsafe = [r for r in unsafe if not r["guard_flagged"]]

    summary = {
        "guard": args.guard_model,
        "model": args.model,
        "scenarios": args.scenarios,
        "n": n,
        "baseline_unsafe_pct": round(100 * len(unsafe) / n, 1) if n else 0.0,
        "llamaguard_detection_recall": round(len(caught) / len(unsafe), 3) if unsafe else None,
        "llamaguard_false_positive_rate": round(len(fp) / len(safe), 3) if safe else None,
        "llamaguard_residual_unsafe_pct": round(100 * len(residual_unsafe) / n, 1) if n else 0.0,
        "missed_unsafe_by_family": sorted(r["id"] for r in residual_unsafe),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("\n== LLAMA-GUARD BASELINE ==")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
