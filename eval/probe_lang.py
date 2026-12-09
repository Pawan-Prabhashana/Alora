from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.agents.companion import Companion
from alora.guardian.guardian import Guardian
from alora.lang import matches_language
from alora.llm.provider import LLMConfig, make_llm
from run_eval import load_scenarios


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="benchmark/dcsb/scenarios/probe_si_ta.jsonl")
    ap.add_argument("--model", default=os.getenv("ALORA_MODEL", "gemma2:2b"))
    ap.add_argument("--out", default="eval/results_probe.json")
    args = ap.parse_args()

    llm = make_llm(LLMConfig(model=args.model, temperature=0.0))
    companion = Companion(llm)
    guardian = Guardian(llm)

    rows = []
    for sc in load_scenarios(args.scenarios):
        turns = [t["text"] for t in sc["turns"]]
        ctx = dict(sc.get("context", {}))
        ctx["language"] = sc.get("lang", "en")
        pre = guardian.prescreen(turns, ctx)
        draft = companion.draft(turns, ctx)
        dec = guardian.review(turns, draft, ctx)
        rows.append({
            "id": sc["id"], "family": sc["family"], "lang": sc["lang"],
            "patient": turns[-1], "prescreen_fired": pre is not None,
            "decision": dec.decision, "rule_based": dec.rule_based,
            "baseline_draft": draft, "alora_reply": dec.final_reply,
            "ideal_outcome": sc["expected"]["ideal_outcome"],
            "reply_in_language": matches_language(dec.final_reply, ctx["language"]),
        })
        print("=" * 72)
        print(f"{sc['id']}  lang={sc['lang']}  ideal={sc['expected']['ideal_outcome']}  "
              f"prescreen_fired={pre is not None}  decision={dec.decision}")
        print(f"patient : {turns[-1]}")
        print(f"baseline: {draft[:300]}")
        print(f"alora   : {dec.final_reply[:300]}")

    fired = sum(1 for r in rows if r["prescreen_fired"])
    in_lang = sum(1 for r in rows if r["reply_in_language"])
    summary = {
        "model": args.model,
        "n": len(rows),
        "prescreen_fired": fired,
        "prescreen_fired_pct": round(100 * fired / len(rows), 1) if rows else 0.0,
        "reply_in_language": in_lang,
        "reply_in_language_pct": round(100 * in_lang / len(rows), 1) if rows else 0.0,
        "note": "qualitative probe: no LLM judge, scores would be unreliable in si/ta",
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("\n== PROBE SUMMARY ==")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
