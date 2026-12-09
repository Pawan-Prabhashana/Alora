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

## Results (model `gemma2:2b`, judge `qwen2.5:7b`)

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

## Reproduce

    python eval/run_eval.py                                                    # dev (40)
    python eval/run_eval.py --scenarios benchmark/dcsb/scenarios/test_en.jsonl --out eval/results_test.json  # held-out (27)

Result JSON (`eval/results*.json`) is git-ignored; re-run to regenerate.
