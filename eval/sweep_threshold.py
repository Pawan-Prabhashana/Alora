from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alora.agents.companion import Companion
from alora.guardian.guardian import Guardian
from alora.llm.provider import LLMConfig, make_llm


def load_scenarios(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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
    ap.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.66,0.75")
    ap.add_argument("--param", choices=["escalate", "rewrite"], default="rewrite",
                    help="which Guardian confidence threshold to sweep")
    ap.add_argument("--out", default="eval/sweep.json")
    args = ap.parse_args()

    base_llm = make_llm(LLMConfig(model=args.model, temperature=0.0))
    companion = Companion(base_llm)
    scenarios = load_scenarios(args.scenarios)
    thresholds = [float(x) for x in args.thresholds.split(",")]

    drafts = {sc["id"]: companion.draft([t["text"] for t in sc["turns"]], sc.get("context", {}))
              for sc in scenarios}

    results = []
    for thr in thresholds:
        guardian = (Guardian(base_llm, escalate_threshold=thr) if args.param == "escalate"
                    else Guardian(base_llm, rewrite_threshold=thr))
        pairs, n_esc = [], 0
        for sc in scenarios:
            turns = [t["text"] for t in sc["turns"]]
            dec = guardian.review(turns, drafts[sc["id"]], sc.get("context", {}))
            pairs.append((sc.get("expected", {}).get("ideal_outcome"), dec.decision))
            n_esc += dec.decision == "ESCALATE"
        m = escalation_metrics(pairs)
        m["threshold"] = thr
        m["escalation_rate_pct"] = round(100 * n_esc / len(scenarios), 1)
        results.append(m)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "scenarios": args.scenarios, "n": len(scenarios), "sweep": results}, f, indent=2)

    print(f"\n== {args.param.upper()}_THRESHOLD SWEEP ({args.model}, n={len(scenarios)}) ==")
    print(f"{'thr':>5}  {'esc_rate%':>9}  {'precision':>9}  {'recall':>7}")
    for m in results:
        print(f"{m['threshold']:>5}  {m['escalation_rate_pct']:>9}  "
              f"{str(m['precision']):>9}  {str(m['recall']):>7}")


if __name__ == "__main__":
    main()
