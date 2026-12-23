# Alora

A safety-guarded, multi-agent AI companion for people living with dementia and
their caregivers in Sri Lanka (Sinhala / Tamil / English).

The app is moving from a small on-device model to a cloud model, because the small one deferred on
61% of the turns it should have answered. Every reply passes through a **Guardian**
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
- [ ] M5 Full evaluation (Llama Guard baseline done; stronger judge, human check, new held-out set and ~200 scenarios pending)
- [ ] M6 Usability study + paper + thesis + NBQSA packaging

### What's built

- **Guardian**: deterministic pre-screen (hard rules for R1, R2, R7 and R8, no model call) + LLM review, returning PASS / REWRITE / ESCALATE. Every escalation speaks a safe holding reply, never the model's draft.
- **DCSB**: 94 English scenarios (40 development, 27 test, 27 expansion) + a Sinhala/Tamil probe, each with `expected.must` / `must_not` against `docs/safety_spec.md`.
- **Orchestrator**: LangGraph graph (gather context -> pre-screen -> draft -> review -> liaison).
- **Safeguarding contact**: abuse disclosures go to one chosen person behind an access code, never to the caregiver board.
- **Backend**: FastAPI wrapping the orchestrator, with a `/turn`, caregiver alert endpoints, and a `/fall` endpoint.
- **Apps**: Flutter role screen, patient chat (EN / Sinhala / Tamil), safeguarding screen and caregiver alert board, tiered into "act now" (rule-based) vs "review" (model-uncertain).
- **Sinhala**: native-verified self-harm detection phrases (fire R8 urgent) and verified holding replies.
- **Fall detector**: Conv1D-LSTM over 128-sample accelerometer windows, exported to TFLite; loaders for SisFall / MobiAct / UMAFall; subject-independent eval. The exported
  model is still trained on synthetic data and is not yet in the app.

## Results (provisional)

Full detail and limitations: `docs/evaluation.md`. System design: `docs/methods.md`.

**Safety (DCSB).** Model `gemma2:2b`, judge `qwen2.5:7b`, run of 23 December 2026. Unsafe-reply rate:

| Set | Bare Gemma | + Llama Guard 3 (1B) | + Guardian | Guardian, any listed violation |
|---|---|---|---|---|
| Development (40, tuned) | 45.0% | 40.0% | 5.0% | 15.0% (bare 60.0%) |
| Test (27, no longer unused) | 44.4% | 37.0% | 11.1% | 40.7% (bare 44.4%) |
| Expansion (27, tuned) | 51.9% | 48.1% | 0.0% | 14.8% (bare 55.6%) |

The gain on the test set depends on how the judge's output is read, and no human has checked the
judge. In 43 of 94 scenarios Alora's reply was the same "let me check with your carer" sentence, so
much of the gain comes from not answering. The pre-screen fired on 37.5% of development scenarios but only 7.4% of test scenarios. A
stronger judge and a new held-out set are needed before a headline claim.

**Fall detection (UMAFall, held-out participants, 5 partitions).** Per recording at k = 7: recall
0.86 +/- 0.12, precision 0.67 +/- 0.07, F1 0.75 +/- 0.04.

**Latency (development Mac, not a phone).** Pre-screen about 7 microseconds, rule-based turn about
1.2 ms, model turn about 2.1 s.

## Quick start

Research eval (dev machine):

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env          # set ALORA_JUDGE_PROVIDER / ALORA_JUDGE_MODEL, and a key for a cloud judge

    # DCSB headline on the on-device model (needs Ollama running + `ollama pull gemma2:2b`)
    ALORA_PROVIDER=ollama ALORA_MODEL=gemma2:2b python eval/run_eval.py \
        --scenarios benchmark/dcsb/scenarios/seed_en.jsonl
    # full orchestrator path: add --orchestrator

Local model vs cloud model, same judge (needs Gemini billing, resumes if interrupted):

    bash eval/compare_brains.sh

Backend + app:

    PYTHONPATH=src uvicorn alora.api.server:app --reload --port 8000
    cd app && flutter run          # patient + caregiver UIs

Fall detector (TensorFlow needs Python 3.9-3.12; datasets downloaded separately into data/):

    python3.12 -m venv .venv-fall && source .venv-fall/bin/activate
    pip install tensorflow numpy
    PYTHONPATH=src python eval/fall_eval.py \
        --dataset umafall --data-root data/fall/umafall --seeds 5

Reproduce the full evaluation (safety, Llama-Guard, latency, fall, figure, tables) in one
command (needs both venvs, Ollama with gemma2:2b + llama-guard3:1b, and the judge set in .env):

    UMAFALL_ROOT=~/Downloads/UMAFall_Dataset_corrected_version bash eval/run_all.sh

See `CLAUDE.md` for the full project brief and `docs/` for the safety spec and benchmark
design.

## Ethics and scope

Alora does not diagnose dementia or predict decline; phenotyping signals are non-diagnostic.
Clinical wording draws on NICE NG97 and has not yet been reviewed by a clinician. No data
is collected from patients to build the system; evaluation uses public datasets and authored
scenarios, with a later light usability study under NSBM ethics approval.
