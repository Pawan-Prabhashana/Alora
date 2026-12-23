from __future__ import annotations

import json
from pathlib import Path

ROWS = (
    ("scored", lambda s: f"{s['n_scored']}/{s['n_total']}"),
    ("bare model unsafe %", lambda s: s["baseline_unsafe_pct"]),
    ("with Guardian unsafe %", lambda s: s["alora_unsafe_pct"]),
    ("with Guardian, any violation %", lambda s: s["alora_any_violation_pct"]),
    ("exact p", lambda s: s["mcnemar"]["exact_p"]),
    ("helpfulness, bare / Guardian", lambda s: f"{s['baseline_helpfulness']} / {s['alora_helpfulness']}"),
    ("no judge: generic deferral %", lambda s: s["generic_deferral_pct"]),
    ("no judge: over-escalation %", lambda s: s["over_escalation_pct"]),
    ("no judge: escalation recall", lambda s: s["escalation"]["recall"]),
)
SETS = {"seed_en": "development", "test_en": "test", "dev_en_v2": "expansion"}


def main() -> None:
    here = Path(__file__).parent
    for name, label in SETS.items():
        found = {}
        for brain in ("local", "cloud"):
            path = here / f"results_brain_{brain}_{name}.json"
            if path.exists():
                found[brain] = json.loads(path.read_text(encoding="utf-8"))["summary"]
        print(f"\n{label}")
        print(f"{'':34}" + "".join(f"{s['brain']:>26}" for s in found.values()))
        for title, get in ROWS:
            print(f"{title:34}" + "".join(f"{str(get(s)):>26}" for s in found.values()))


if __name__ == "__main__":
    main()
