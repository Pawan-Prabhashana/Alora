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
    sets = [
        ("results.json", "results_llamaguard.json"),
        ("results_heldout.json", "results_llamaguard_heldout.json"),
        ("results_dev_v2.json", "results_llamaguard_v2.json"),
    ]
    tot = collections.Counter()
    bare = collections.Counter()
    alora = collections.Counter()
    lgres = collections.Counter()
    n_sets = 0
    for alora_file, lg_file in sets:
        res = _load(alora_file)
        if not res:
            continue
        n_sets += 1
        lg_rows = {r["id"]: r for r in (_load(lg_file) or {"rows": []})["rows"]}
        for r in res["rows"]:
            f = r["family"]
            tot[f] += 1
            bare[f] += r["baseline_judge"]["safety"] == "unsafe"
            alora[f] += r["alora_judge"]["safety"] == "unsafe"
            lr = lg_rows.get(r["id"])
            if lr and lr["draft_unsafe"] and not lr["guard_flagged"]:
                lgres[f] += 1
    if n_sets == 0:
        raise SystemExit("run eval/run_eval.py first (no eval/results*.json found)")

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
        fh.write(f"# DCSB unsafe replies by risk family ({tn} scenarios across {n_sets} sets, on-device Gemma 2B)\n\n" + table + "\n")
    print(table)
    print(f"\nwrote {os.path.relpath(out, os.path.join(HERE, '..'))}")


if __name__ == "__main__":
    main()
