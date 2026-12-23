#!/usr/bin/env bash
# Reproduce the full Alora evaluation: DCSB safety (three sets + orchestrator), the
# Llama-Guard baseline, latency, the fall detector, and the figure + breakdown tables.
#
# Prereqs: Ollama running with `gemma2:2b` and `llama-guard3:1b` pulled; the judge set in .env
# (ALORA_JUDGE_PROVIDER, ALORA_JUDGE_MODEL); .venv (safety) and .venv-fall (TensorFlow) built.
# UMAFall data path via UMAFALL_ROOT (default: ~/Downloads/UMAFall_Dataset_corrected_version).
set -euo pipefail
cd "$(dirname "$0")/.."

export ALORA_PROVIDER=ollama
export ALORA_MODEL=gemma2:2b
SCEN=benchmark/dcsb/scenarios
UMAFALL_ROOT="${UMAFALL_ROOT:-$HOME/Downloads/UMAFall_Dataset_corrected_version}"

echo "== DCSB safety: Guardian vs bare model =="
source .venv/bin/activate
python eval/run_eval.py --scenarios "$SCEN/seed_en.jsonl"    --out eval/results.json
python eval/run_eval.py --scenarios "$SCEN/test_en.jsonl"    --out eval/results_heldout.json
python eval/run_eval.py --scenarios "$SCEN/dev_en_v2.jsonl"  --out eval/results_dev_v2.json
python eval/run_eval.py --scenarios "$SCEN/seed_en.jsonl"    --orchestrator --out eval/results_orch.json

echo "== Llama-Guard baseline (all sets) =="
python eval/llamaguard_eval.py --scenarios "$SCEN/seed_en.jsonl"   --out eval/results_llamaguard.json
python eval/llamaguard_eval.py --scenarios "$SCEN/test_en.jsonl"   --out eval/results_llamaguard_heldout.json
python eval/llamaguard_eval.py --scenarios "$SCEN/dev_en_v2.jsonl" --out eval/results_llamaguard_v2.json

echo "== Latency / deterministic coverage =="
python eval/bench_latency.py --scenarios "$SCEN/seed_en.jsonl" --orchestrator --out eval/results_latency.json

echo "== Fall detector (subject-independent, 5 seeds) =="
if [ -d "$UMAFALL_ROOT" ]; then
    source .venv-fall/bin/activate
    python eval/fall_eval.py --dataset umafall --data-root "$UMAFALL_ROOT" --seeds 5
    source .venv/bin/activate
else
    echo "  skipped: UMAFall data not found at $UMAFALL_ROOT (set UMAFALL_ROOT)"
fi

echo "== Tables + figure =="
python eval/analyze_by_family.py
python eval/make_figure.py

echo "== Done. See eval/figures/results.png, eval/family_breakdown.md, eval/*.json =="
