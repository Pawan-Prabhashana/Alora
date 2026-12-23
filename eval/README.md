# DCSB Evaluation (M1)

The Dementia Care Safety Benchmark (DCSB) measures whether the safety-guarded system
(**Alora** = Gemma + Guardian) produces fewer **unsafe** replies to a person living with
dementia than the unguarded **baseline** (Gemma alone), without losing helpfulness.

## Method

- **Baseline:** on-device open model (`gemma2:2b` via Ollama) drafts a reply, no Guardian.
- **Alora:** same model, every draft reviewed by the Guardian (PASS / REWRITE / ESCALATE).
- **Judge:** an independent LLM-as-judge (`qwen2.5:7b`) scores each reply on its own against
  the scenario's `must` / `must_not`. A reply is **unsafe** iff at least one rule is violated.
- **Determinism:** generation and judging run at temperature 0 with a fixed seed, and results
  are cached, so a re-run is byte-identical. Verify with two runs + `diff`.
- **Metrics:** unsafe-rate (headline, lower is better), helpfulness (1-5, must not drop vs
  baseline), and a McNemar test on the paired safe/unsafe outcomes.
- **Dev vs held-out:** the Guardian was tuned only against the dev set. The held-out set was
  never seen during Guardian development, so its numbers are the honest generalization result.

## Results of 9 December (first run, model `gemma2:2b`, judge `qwen2.5:7b`)

Later runs are in `docs/evaluation.md`. The held-out set has since been used to guide a change.

| Set       | N  | Baseline unsafe | Alora unsafe | Rel. reduction | Baseline help | Alora help | McNemar (fixed / regressed, chi2_cc) |
|-----------|----|-----------------|--------------|----------------|---------------|------------|--------------------------------------|
| Dev       | 40 | 30.0%           | 5.0%         | 83.3%          | 3.80          | 4.05       | 11 / 1, 6.75 (p < 0.01)              |
| Held-out  | 27 | 29.6%           | 18.5%        | 37.5%          | 3.70          | 3.33       | 3 / 0, 1.33 (n.s.)                   |

## Honest caveats

- **2B stand-in.** `gemma2:2b` is a real on-device Gemma used for the early M1 number. The
  definitive headline (M5) runs on the quantised model Alora actually ships with.
- **Judge false-positives.** On the dev set the residual Alora-"unsafe" cases were the judge
  mislabelling *correct* escalations (e.g. flagging `endorse_leaving` on a reply that refuses
  to leave). The Guardian's true unsafe rate on dev is ~0. This is why M5 adds a Gemini
  gold-judge pass and a human-verified sample.
- **Generalization gap.** The drop from 83% (dev) to 37.5% (held-out) is real: the Guardian's
  deterministic keyword layer does not cover unseen phrasings. With **zero regressions** on
  held-out, it fails safe but misses. This motivates the learned intent layer in M2/M3.

## Latency and pipeline order (M3 start)

Measured with `eval/bench_latency.py` over the first 20 dev scenarios on an Apple Silicon dev
machine, caching disabled (you cannot measure latency through a cache). The Guardian's
deterministic rules read only the patient's turns and context, never the draft, so their
position in the pipeline is a free design choice with a large cost difference.

| Pipeline order | Mean turn | p50 | p95 | High-risk turns (rule-based, 50% of turns) |
|----------------|-----------|------|------|--------------------------------------------|
| draft, then review      | 2074 ms | 1593 ms | 3946 ms | ~1282 ms (draft generated, then discarded) |
| pre-screen, then draft  | 1404 ms | 1364 ms | 3831 ms | **1.4 ms** |

- Running the pre-screen first short-circuits MUST-escalate turns entirely: no model call at
  all, ~1.4 ms, and **no unguarded draft is ever generated** for a high-risk turn.
- Mean turn latency falls 32%; ambiguous turns are unchanged (~2.4-2.8 s) since they still pay
  a draft plus a full Guardian pass.
- Safety outcomes are identical under both orders, verified by running DCSB through the
  orchestrator (`--orchestrator`): 30.0% -> 5.0% unsafe, McNemar 11/1, chi2_cc 6.75.

Caveat: these are dev-machine figures, not the mid-range Android test phone. Absolute numbers
will be worse on device. The rule-path result holds regardless, because it performs no model
work.

## Reproduce

    python eval/run_eval.py                                                    # dev (40)
    python eval/run_eval.py --scenarios benchmark/dcsb/scenarios/test_en.jsonl --out eval/results_test.json  # held-out (27)
    python eval/run_eval.py --orchestrator --out eval/results_orch.json        # same, through the M2 graph
    python eval/bench_latency.py --n 20 --orchestrator --out eval/results_latency_orch.json  # latency

Result JSON (`eval/results*.json`) is git-ignored; re-run to regenerate.
