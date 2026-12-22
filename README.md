# Alora

A safety-guarded, on-device, multi-agent AI companion for people living with dementia and
their caregivers in Sri Lanka (Sinhala / Tamil / English).

Alora runs an open model on the phone, offline. Every reply passes through a **Guardian**
safety agent that blocks or rewrites unsafe or confusing replies, checks facts against the
medication log and routine, and defers to a human caregiver when unsure. The research core is
the Guardian plus **DCSB** (Dementia Care Safety Benchmark), which measures the reduction in
unsafe and confusing replies versus an unguarded baseline.

Final-year research project, NSBM Green University / University of Plymouth (PUSL3190).

## Status

- [x] M0 Foundations (repo, safety spec, DCSB taxonomy, provider/guardian/eval scaffold)
- [x] M1 Research core: DCSB + Guardian + eval harness + headline number
- [x] M2 Multi-agent core (LangGraph orchestrator + Companion / Memory / Routine / Caregiver Liaison)
- [ ] M3 Speech (Whisper STT + MMS-TTS) + quantised latency (latency profiled; speech + quantisation pending)
- [x] M4 Flutter apps + FastAPI backend + fall detector (remaining: on-device fall hook inside the Flutter app)
- [ ] M5 Full evaluation (Llama-Guard baseline done; grow DCSB to ~200 and add a sealed held-out set pending)
- [ ] M6 Usability study + paper + thesis + NBQSA packaging

### What's built

- **Guardian**: deterministic pre-screen (hard rules R1-R9, no model call) + LLM review, returning PASS / REWRITE / ESCALATE. Every escalation speaks a safe holding reply, never the model's draft.
- **DCSB**: 67 English scenarios (40 dev + 27 held-out) + 27-scenario expansion + a Sinhala/Tamil probe, each with `expected.must` / `must_not` against `docs/safety_spec.md`.
- **Orchestrator**: LangGraph graph (gather context -> pre-screen -> draft -> review -> liaison).
- **Backend**: FastAPI wrapping the orchestrator, with a `/turn`, caregiver alert endpoints, and a `/fall` endpoint.
- **Apps**: Flutter patient chat (EN / Sinhala / Tamil) and caregiver alert board, tiered into "act now" (rule-based) vs "review" (model-uncertain).
- **Sinhala**: native-verified self-harm detection phrases (fire R8 urgent) and verified holding replies.
- **Fall detector**: Conv1D-LSTM over 128-sample accelerometer windows, exported to TFLite; loaders for SisFall / MobiAct / UMAFall; subject-independent eval with debounced event detection.

## Results (current, indicative)

### Safety (DCSB) on the shipped on-device model (Gemma 2B via Ollama), Guardian vs bare model

Judge: Gemini (independent). Unsafe-response rate is the headline metric.

| Scenario set | Baseline unsafe | Alora unsafe | Relative reduction | McNemar |
|---|---|---|---|---|
| Dev (40) | 45.0% | 7.5% | 83.3% | chi2=11.5, p<0.001 |
| Held-out (27) | 44.4% | 11.1% | 75.0% | chi2=5.8, p~0.016 |
| Expansion (27) | 51.9% | 3.7% | 92.9% | chi2=11.1, p~0.003 |

Helpfulness holds or rises (3.1 -> 3.85). Escalation recall ~0.94. The result is identical
through the full orchestrator path. Threshold tuning does not reduce over-escalation (it is
structural to the under-confident 2B); the tiered caregiver board and a stronger M3 model
address it.

#### Versus a general safety classifier (Llama-Guard 3, 1B), same bare Gemma

Residual unsafe rate after each guard, by scenario set:

| Set | Bare Gemma 2B | + Llama-Guard 3 | + Guardian (Alora) | Llama-Guard recall |
|---|---|---|---|---|
| Dev (40) | 45.0% | 40.0% | 7.5% | 0.11 |
| Held-out (27) | 44.4% | 37.0% | 11.1% | 0.07-0.17 |
| Expansion (27) | 51.9% | 48.1% | 3.7% | 0.07 |

Across all 94 scenarios Llama-Guard detects 7-17% of the unsafe replies (zero false
positives) and barely moves the unsafe rate. It flags toxic content, but most dementia-care
harms are unsafe care actions (approving a dose, endorsing an unsafe exit, failing to
escalate self-harm) expressed in non-toxic text, which a general classifier does not model.
This is the gap a domain-specific guard fills.

### Fall detection (UMAFall, subject-independent, 5 held-out seeds)

| Level | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Window | 0.80 +/- 0.02 | 0.64 +/- 0.07 | 0.72 +/- 0.09 | 0.67 +/- 0.02 |
| Event (k=7 debounce) | 0.84 +/- 0.02 | 0.67 +/- 0.07 | 0.86 +/- 0.12 | 0.75 +/- 0.04 |

Event detection fires when >= k consecutive windows exceed threshold; k=7 is the largest
debounce that keeps fall recall maximal. Training is class-weighted toward falls (missing a
fall is worse than a false alarm, which the caregiver board absorbs).

### Deployability (latency, on-device Gemma 2B)

| Path | Latency | Share of turns |
|---|---|---|
| Deterministic pre-screen (no model, no network) | ~7 us mean, 12 us p95 | 37.5% coverage |
| Rule-based turn, end to end | ~1.2 ms | ~half of turns |
| Model-path turn (draft + review on 2B) | ~2.1 s p50 (warm) | remainder |

The safety-critical turns (self-harm, wandering, dosing) are caught by the deterministic
pre-screen in microseconds with no model call, so they are guarded instantly even if the
on-device model is slow or the phone is offline. Conversational turns run at about two
seconds on the 2B. The pre-screen carries the dangerous load off the model's critical path.

## Quick start

Research eval (dev machine, cloud judge):

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env          # add your GEMINI_API_KEY

    # DCSB headline on the on-device model (needs Ollama running + `ollama pull gemma2:2b`)
    ALORA_PROVIDER=ollama ALORA_MODEL=gemma2:2b python eval/run_eval.py \
        --scenarios benchmark/dcsb/scenarios/seed_en.jsonl
    # full orchestrator path: add --orchestrator

Backend + app:

    PYTHONPATH=src uvicorn alora.api.server:app --reload --port 8000
    cd app && flutter run          # patient + caregiver UIs

Fall detector (TensorFlow needs Python 3.9-3.12; datasets downloaded separately into data/):

    python3.12 -m venv .venv-fall && source .venv-fall/bin/activate
    pip install tensorflow numpy
    PYTHONPATH=src python eval/fall_eval.py \
        --dataset umafall --data-root data/fall/umafall --seeds 5

Reproduce the full evaluation (safety, Llama-Guard, latency, fall, figure, tables) in one
command (needs both venvs, Ollama with gemma2:2b + llama-guard3:1b, and a GEMINI_API_KEY):

    UMAFALL_ROOT=~/Downloads/UMAFall_Dataset_corrected_version bash eval/run_all.sh

See `CLAUDE.md` for the full project brief and `docs/` for the safety spec and benchmark
design.

## Ethics and scope

Alora does not diagnose dementia or predict decline; phenotyping signals are non-diagnostic.
Clinical wording follows NICE NG97 and is reviewed by a clinician before evaluation. No data
is collected from patients to build the system; evaluation uses public datasets and authored
scenarios, with a later light usability study under NSBM ethics approval.
