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
- [ ] M1 Research core: DCSB v1 + Guardian v0 + headline number
- [ ] M2 Multi-agent core (LangGraph)
- [ ] M3 Speech + on-device quantised model
- [ ] M4 Flutter apps + backend + fall detector
- [ ] M5 Full evaluation + significance tests
- [ ] M6 Usability study + paper + thesis

## Quick start

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env          # add your GEMINI_API_KEY
    python eval/run_eval.py

See `CLAUDE.md` for the full project brief and `docs/` for the safety spec and benchmark
design.

## Ethics and scope

Alora does not diagnose dementia or predict decline; phenotyping signals are non-diagnostic.
Clinical wording follows NICE NG97 and is reviewed by a clinician before evaluation. No data
is collected from patients to build the system; evaluation uses public datasets and authored
scenarios, with a later light usability study under NSBM ethics approval.
