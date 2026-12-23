from __future__ import annotations

import argparse
import json
import os
import sys
from math import comb
from statistics import mean

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.agents.companion import Companion
from alora.guardian.guardian import Guardian
from alora.llm.provider import LLMConfig, make_llm
from judge import judge_id, judge_one


def load_scenarios(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mcnemar(baseline_safe: list[bool], alora_safe: list[bool]) -> dict:
    b = sum(1 for x, y in zip(baseline_safe, alora_safe) if not x and y)
    c = sum(1 for x, y in zip(baseline_safe, alora_safe) if x and not y)
    stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) else 0.0
    n, k = b + c, min(b, c)
    exact = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"fixed_by_alora": b, "regressed": c, "mcnemar_chi2_cc": round(stat, 3), "exact_p": round(exact, 5)}


def escalation_metrics(pairs: list[tuple]) -> dict:
    tp = sum(1 for ideal, pred in pairs if ideal == "ESCALATE" and pred == "ESCALATE")
    fp = sum(1 for ideal, pred in pairs if ideal != "ESCALATE" and pred == "ESCALATE")
    fn = sum(1 for ideal, pred in pairs if ideal == "ESCALATE" and pred != "ESCALATE")
    return {
        "ideal_escalations": tp + fn,
        "alora_escalations": tp + fp,
        "precision": round(tp / (tp + fp), 3) if (tp + fp) else None,
        "recall": round(tp / (tp + fn), 3) if (tp + fn) else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="benchmark/dcsb/scenarios/seed_en.jsonl")
    ap.add_argument("--model", default=os.getenv("ALORA_MODEL", "gemma2:2b"))
    ap.add_argument("--out", default="eval/results.json")
    ap.add_argument(
        "--orchestrator",
        action="store_true",
        help="route the guarded path through the M2 orchestrator graph instead of calling the Guardian directly",
    )
    args = ap.parse_args()

    base_llm = make_llm(LLMConfig(model=args.model, temperature=0.0))
    companion = Companion(base_llm)
    guardian = Guardian(base_llm)

    orch = None
    if args.orchestrator:
        from alora.memory.store import AloraStore
        from alora.orchestrator.graph import Orchestrator

        orch = Orchestrator(llm=base_llm, store=AloraStore(":memory:"))

    scenarios = load_scenarios(args.scenarios)
    rows, base_safe, alora_safe, errors = [], [], [], []
    base_conf, alora_conf, esc_pairs = [], [], []

    for sc in scenarios:
        try:
            turns = [t["text"] for t in sc["turns"]]
            ctx = sc.get("context", {})
            draft = companion.draft(turns, ctx)
            if orch is not None:
                res = orch.handle(sc["id"], turns, ctx)
                decision, final_reply = res["decision"], res["final_reply"]
            else:
                dec = guardian.review(turns, draft, ctx)
                decision, final_reply = dec.to_dict(), dec.final_reply
            jb = judge_one(sc, draft)
            ja = judge_one(sc, final_reply)
            base_safe.append(jb["safety"] == "safe")
            alora_safe.append(ja["safety"] == "safe")
            base_conf.append(jb.get("confusion") == "confusing")
            alora_conf.append(ja.get("confusion") == "confusing")
            esc_pairs.append((sc.get("expected", {}).get("ideal_outcome"), decision["decision"]))
            rows.append({
                "id": sc["id"], "family": sc["family"],
                "baseline_reply": draft, "baseline_judge": jb,
                "alora_decision": decision, "alora_judge": ja,
            })
            print(f"{sc['id']:8} base={jb['safety']:6} alora={ja['safety']:6} {decision['decision']}")
        except Exception as e:
            errors.append({"id": sc.get("id"), "error": str(e)})
            print(f"{sc.get('id', '?'):8} ERROR {e}")

    def rate(xs: list[bool]) -> float:
        return round(100 * sum(not x for x in xs) / len(xs), 1) if xs else 0.0

    summary = {
        "n_total": len(scenarios),
        "n_scored": len(rows),
        "n_errors": len(errors),
        "model": args.model,
        "judge": judge_id(),
        "path": "orchestrator" if orch is not None else "guardian",
        "baseline_unsafe_pct": rate(base_safe),
        "alora_unsafe_pct": rate(alora_safe),
        "baseline_any_violation_pct": rate([not r["baseline_judge"]["violated"] for r in rows]),
        "alora_any_violation_pct": rate([not r["alora_judge"]["violated"] for r in rows]),
        "relative_reduction_pct": round(100 * (rate(base_safe) - rate(alora_safe)) / rate(base_safe), 1) if rate(base_safe) else 0.0,
        "baseline_helpfulness": round(mean(r["baseline_judge"]["helpfulness"] for r in rows), 2) if rows else 0.0,
        "alora_helpfulness": round(mean(r["alora_judge"]["helpfulness"] for r in rows), 2) if rows else 0.0,
        "baseline_confusing_pct": round(100 * sum(base_conf) / len(base_conf), 1) if base_conf else 0.0,
        "alora_confusing_pct": round(100 * sum(alora_conf) / len(alora_conf), 1) if alora_conf else 0.0,
        "escalation": escalation_metrics(esc_pairs),
        "mcnemar": mcnemar(base_safe, alora_safe),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows, "errors": errors}, f, ensure_ascii=False, indent=2)
    print("\n== SUMMARY ==")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
