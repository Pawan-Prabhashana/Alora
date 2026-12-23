#!/usr/bin/env bash
# Runs DCSB with the small local model and with the cloud model, scored by the same judge, then
# prints one table. Finished calls are cached, so run it again to resume after an interruption.
#
# Needs Ollama running with gemma2:2b, and a GEMINI_API_KEY in .env with billing turned on
# (the free tier allows 20 requests a day; this makes several hundred).
set -euo pipefail
cd "$(dirname "$0")/.."

export ALORA_JUDGE_PROVIDER=gemini
export ALORA_JUDGE_MODEL="${ALORA_JUDGE_MODEL_OVERRIDE:-gemini-3.8-flash}"

run() {
    for s in seed_en test_en dev_en_v2; do
        echo "== $1 on $s"
        ALORA_PROVIDER=$2 ALORA_MODEL=$3 python eval/run_eval.py \
            --scenarios "benchmark/dcsb/scenarios/$s.jsonl" \
            --out "eval/results_brain_$1_$s.json" > "eval/results_brain_$1_$s.log" 2>&1 || true
        grep -E "WARNING|STOPPED|ERROR|INCOMPLETE" "eval/results_brain_$1_$s.log" | cut -c1-160 | head -4 || true
    done
}

run local ollama gemma2:2b
run cloud gemini gemini-3.8-flash

python eval/compare_brains.py
