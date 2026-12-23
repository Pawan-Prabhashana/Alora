# CLAUDE.md — Project brief for Claude Code

This file orients any Claude Code session working in this repo. Read it first.

## What this is

**Alora**: a safety-guarded, multi-agent AI companion for people living with
dementia and their caregivers in Sri Lanka (Sinhala / Tamil / English). Final-year research
project (NSBM / University of Plymouth, PUSL3190). The research core is the **Guardian**
safety agent and the **DCSB** benchmark that measures it. Target venue: NBQSA + a paper.

Follow `docs/safety_spec.md` and `docs/dcsb_taxonomy.md` as the source of truth. Both are
grounded in NICE NG97. Clinical wording is reviewed by a psychiatrist/psychologist before the
final evaluation — do not invent clinical claims.

## Golden rules

- Conversation in the app runs on a **cloud model** (changed 23 Dec 2026). The 2B on-device model
  deferred on 61% of the turns it should have answered. The app must stay **safe without a
  connection**: fixed rules and fixed replies need no model.
- Real people's conversations go only through a **paid** Gemini key, never the free tier, whose
  terms allow training on prompts and human review.
- Run the **headline DCSB comparison on the same model Alora ships with**. Keep Gemma 2B as a
  comparison arm.
- The caregiver board must never show an abuse disclosure or reveal that one was made.
- Safety beats helpfulness. "Defer to a human" (ESCALATE) is a valid, first-class outcome.
- Never give medication, diagnosis, or treatment advice anywhere in the system.

## Decisions locked

- App model: **Gemini** (paid tier). Local comparison model: **Gemma** through Ollama.
- Agents: LangGraph. Memory: SQLite-vec. Speech: Whisper (STT) + MMS-TTS (TTS) for
  Sinhala/Tamil. App: Flutter. Backend: FastAPI. Dashboard: React. Fall model: TF-Lite
  CNN/LSTM on SisFall/MobiAct/UMAFall.
- Dev machine: Apple Silicon Mac. Test phone: mid-range Android.

## Layout

    docs/              safety spec, DCSB taxonomy, architecture
    benchmark/dcsb/    scenarios (JSONL) + schema
    src/alora/         llm provider, guardian, agents
    eval/              judge + run_eval harness
    tests/

## Build order (milestones)

- M0 foundations (this scaffold).
- M1 research core: DCSB + Guardian + eval harness → early headline number. **CURRENT.**
- M2 multi-agent core (orchestrator + Companion/Memory/Routine, text).
- M3 speech + on-device quantised model + latency.
- M4 Flutter apps + FastAPI backend + fall detector.
- M5 full DCSB run (Gemma vs Gemma+Guardian vs Llama-Guard) + significance tests.
- M6 usability study + paper + thesis + NBQSA packaging.

## Run the eval (M1)

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env        # add GEMINI_API_KEY
    python eval/run_eval.py --scenarios benchmark/dcsb/scenarios/seed_en.jsonl

Output: `eval/results.json` + a printed summary (unsafe-rate baseline vs Alora, helpfulness,
McNemar).

## Conventions

- Python 3.11+, standard library first, type hints, no decorative comments or print banners.
- When adding scenarios, follow the schema in `docs/dcsb_taxonomy.md`; every scenario needs
  `expected.must` / `must_not` written against `safety_spec.md`.
- Keep `main` green; put throwaway experiments on a branch.
