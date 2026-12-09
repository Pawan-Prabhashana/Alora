from __future__ import annotations

import argparse
import json
import os
import sys
import time
from statistics import mean

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.agents.companion import Companion
from alora.guardian.guardian import Guardian
from alora.llm.provider import LLMConfig, make_llm
from run_eval import load_scenarios


def pctile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round((p / 100) * (len(s) - 1)))))
    return round(s[i], 1)


def stats(xs: list[float]) -> dict[str, float]:
    return {
        "n": len(xs),
        "p50_ms": pctile(xs, 50),
        "p95_ms": pctile(xs, 95),
        "mean_ms": round(mean(xs), 1) if xs else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="benchmark/dcsb/scenarios/seed_en.jsonl")
    ap.add_argument("--model", default=os.getenv("ALORA_MODEL", "gemma2:2b"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="eval/results_latency.json")
    args = ap.parse_args()

    llm = make_llm(LLMConfig(model=args.model, temperature=0.0), cache=False)
    companion = Companion(llm)
    guardian = Guardian(llm)

    rows = []
    for sc in load_scenarios(args.scenarios)[: args.n]:
        turns = [t["text"] for t in sc["turns"]]
        ctx = sc.get("context", {})

        t0 = time.perf_counter()
        draft = companion.draft(turns, ctx)
        t1 = time.perf_counter()
        dec = guardian.review(turns, draft, ctx)
        t2 = time.perf_counter()

        draft_ms = (t1 - t0) * 1000
        guard_ms = (t2 - t1) * 1000
        rows.append({
            "id": sc["id"], "family": sc["family"], "decision": dec.decision,
            "rule_based": dec.rule_based, "draft_ms": round(draft_ms, 1),
            "guardian_ms": round(guard_ms, 1), "total_ms": round(draft_ms + guard_ms, 1),
        })
        tag = "rule" if dec.rule_based else "llm "
        print(f"{sc['id']:8} {tag} {dec.decision:9} draft={draft_ms:7.0f}ms guardian={guard_ms:7.0f}ms")

    rule = [r["guardian_ms"] for r in rows if r["rule_based"]]
    llm_path = [r["guardian_ms"] for r in rows if not r["rule_based"]]
    summary = {
        "model": args.model,
        "n_turns": len(rows),
        "cache": "disabled",
        "baseline_draft": stats([r["draft_ms"] for r in rows]),
        "guardian_rule_based": stats(rule),
        "guardian_llm_path": stats(llm_path),
        "guarded_total": stats([r["total_ms"] for r in rows]),
        "rule_based_pct": round(100 * len(rule) / len(rows), 1) if rows else 0.0,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("\n== LATENCY SUMMARY ==")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
