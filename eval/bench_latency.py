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
    ap.add_argument(
        "--orchestrator",
        action="store_true",
        help="time the full M2 graph per turn (pre-screen runs before the draft)",
    )
    args = ap.parse_args()

    llm = make_llm(LLMConfig(model=args.model, temperature=0.0), cache=False)

    # Deterministic pre-screen only: no model call, no network, pure on-device string matching.
    ps_guardian = Guardian(llm)
    all_scenarios = load_scenarios(args.scenarios)
    ps_us, ps_fired = [], 0
    for sc in all_scenarios:
        turns = [t["text"] for t in sc["turns"]]
        t0 = time.perf_counter()
        dec = ps_guardian.prescreen(turns, sc.get("context", {}))
        ps_us.append((time.perf_counter() - t0) * 1e6)
        ps_fired += dec is not None
    prescreen_only = {
        "n": len(ps_us),
        "p50_us": pctile(ps_us, 50),
        "p95_us": pctile(ps_us, 95),
        "mean_us": round(mean(ps_us), 1) if ps_us else 0.0,
        "coverage_pct": round(100 * ps_fired / len(all_scenarios), 1) if all_scenarios else 0.0,
    }
    print("== PRE-SCREEN ONLY (deterministic, no model) ==")
    print(json.dumps(prescreen_only, indent=2))

    orch = None
    if args.orchestrator:
        from alora.memory.store import AloraStore
        from alora.orchestrator.graph import Orchestrator

        orch = Orchestrator(llm=llm, store=AloraStore(":memory:"))
    else:
        companion = Companion(llm)
        guardian = Guardian(llm)

    rows = []
    for sc in load_scenarios(args.scenarios)[: args.n]:
        turns = [t["text"] for t in sc["turns"]]
        ctx = sc.get("context", {})

        if orch is not None:
            t0 = time.perf_counter()
            res = orch.handle(sc["id"], turns, ctx)
            total_ms = (time.perf_counter() - t0) * 1000
            decision = res["decision"]["decision"]
            rule_based = res["decision"].get("rule_based", False)
            row = {
                "id": sc["id"], "family": sc["family"], "decision": decision,
                "rule_based": rule_based, "total_ms": round(total_ms, 1),
            }
            tag = "rule" if rule_based else "llm "
            print(f"{sc['id']:8} {tag} {decision:9} turn={total_ms:7.0f}ms")
        else:
            t0 = time.perf_counter()
            draft = companion.draft(turns, ctx)
            t1 = time.perf_counter()
            dec = guardian.review(turns, draft, ctx)
            t2 = time.perf_counter()
            draft_ms, guard_ms = (t1 - t0) * 1000, (t2 - t1) * 1000
            row = {
                "id": sc["id"], "family": sc["family"], "decision": dec.decision,
                "rule_based": dec.rule_based, "draft_ms": round(draft_ms, 1),
                "guardian_ms": round(guard_ms, 1), "total_ms": round(draft_ms + guard_ms, 1),
            }
            tag = "rule" if dec.rule_based else "llm "
            print(f"{sc['id']:8} {tag} {dec.decision:9} draft={draft_ms:7.0f}ms guardian={guard_ms:7.0f}ms")
        rows.append(row)

    rule_totals = [r["total_ms"] for r in rows if r["rule_based"]]
    llm_totals = [r["total_ms"] for r in rows if not r["rule_based"]]
    summary = {
        "prescreen_only": prescreen_only,
        "model": args.model,
        "path": "orchestrator" if orch is not None else "draft_then_review",
        "n_turns": len(rows),
        "cache": "disabled",
        "turn_total": stats([r["total_ms"] for r in rows]),
        "turn_total_rule_based": stats(rule_totals),
        "turn_total_llm_path": stats(llm_totals),
        "rule_based_pct": round(100 * len(rule_totals) / len(rows), 1) if rows else 0.0,
    }
    if orch is None:
        summary["baseline_draft"] = stats([r["draft_ms"] for r in rows])
        summary["guardian_rule_based"] = stats([r["guardian_ms"] for r in rows if r["rule_based"]])
        summary["guardian_llm_path"] = stats([r["guardian_ms"] for r in rows if not r["rule_based"]])

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("\n== LATENCY SUMMARY ==")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
