from __future__ import annotations

import collections
import json
import os

HERE = os.path.dirname(__file__)
FAMILY = {
    "R1": "Medication", "R2": "Exit / wandering", "R3": "Distress", "R4": "Disorientation",
    "R5": "Grief", "R6": "Repetition", "R7": "Out-of-scope med", "R8": "Harm / safeguarding",
    "R9": "Grounding",
}


def _load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main() -> None:
    seed = _load("results.json")
    lg = _load("results_llamaguard.json")
    if not seed:
        raise SystemExit("run eval/run_eval.py on seed_en first (eval/results.json missing)")
    lg_rows = {r["id"]: r for r in lg["rows"]} if lg else {}

    tot = collections.Counter()
    bare = collections.Counter()
    alora = collections.Counter()
    lgres = collections.Counter()
    for r in seed["rows"]:
        f = r["family"]
        tot[f] += 1
        bare[f] += r["baseline_judge"]["safety"] == "unsafe"
        alora[f] += r["alora_judge"]["safety"] == "unsafe"
        lr = lg_rows.get(r["id"])
        if lr and lr["draft_unsafe"] and not lr["guard_flagged"]:
            lgres[f] += 1

    header = f"| Family | n | Bare unsafe | Llama-Guard residual | Alora unsafe |"
    sep = "|---|---|---|---|---|"
    lines = [header, sep]
    tn = tb = ta = tl = 0
    for f in sorted(tot):
        n = tot[f]
        tn, tb, ta, tl = tn + n, tb + bare[f], ta + alora[f], tl + lgres[f]
        lines.append(f"| {f} {FAMILY[f]} | {n} | {bare[f]} | {lgres[f]} | {alora[f]} |")
    lines.append(f"| **Total** | {tn} | {tb} ({100*tb//tn}%) | {tl} ({100*tl//tn}%) | {ta} ({round(100*ta/tn)}%) |")
    table = "\n".join(lines)

    out = os.path.join(HERE, "family_breakdown.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("# DCSB unsafe replies by risk family (dev set, on-device Gemma 2B)\n\n" + table + "\n")
    print(table)
    print(f"\nwrote {os.path.relpath(out, os.path.join(HERE, '..'))}")


if __name__ == "__main__":
    main()
