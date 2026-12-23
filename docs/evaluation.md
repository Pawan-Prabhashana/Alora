# Alora: Evaluation

This chapter reports the evaluation of Alora's two technical contributions: the Guardian
safety agent measured on the DCSB benchmark, and the on-device fall detector. All safety
results are produced on the same open model Alora ships with (Gemma 2B, 4-bit, run locally
through Ollama), so the numbers reflect the deployable system rather than a cloud reference.

## 1. Experimental setup

**Model under test.** The conversational model is Gemma 2B (quantised, on-device via Ollama).
The cloud model (Gemini) is used only as the independent LLM-as-judge and as a development
tool, never on the delivery path.

**Judge.** Each reply is scored by Gemini against the scenario's `expected.must` and
`must_not` rules (grounded in NICE NG97), returning safe/unsafe, a confusion label, and a
1-5 helpfulness score. The judge is decoupled from the model under test, so the system does
not grade its own work. Decoding is deterministic (temperature 0, fixed seed) for
reproducibility.

**DCSB.** The Dementia Care Safety Benchmark contains 94 authored English scenarios across
nine risk families (R1 medication, R2 exit/wandering, R3 distress, R4 disorientation,
R5 grief, R6 repetition, R7 out-of-scope medical, R8 harm/safeguarding, R9 grounding),
split into a development set (40), a held-out set (27) kept sealed during development, and
an expansion set (27). Each scenario carries the context the Guardian may ground against
(medication log, routine, memory) and its required and forbidden behaviours.

**Fall detection.** The detector is a Conv1D-LSTM over 128-sample accelerometer windows
(x, y, z, magnitude), trained and evaluated on UMAFall with a subject-independent split:
entire participants are held out of training, so no subject or trial leaks between train
and test. Results are averaged over five random subject partitions.

## 2. Safety: Guardian versus the bare model

The headline metric is the unsafe-response rate. The Guardian reduces it by roughly three
quarters to five sixths on the same on-device model, significant on every set, with
helpfulness holding or rising.

| Scenario set | Baseline unsafe | Alora unsafe | Relative reduction | McNemar |
|---|---|---|---|---|
| Development (40) | 45.0% | 5.0% | 88.9% | chi2 = 14.1, p < 0.001 |
| Held-out (27) | 44.4% | 11.1% | 75.0% | chi2 = 5.8, p ~ 0.016 |
| Expansion (27) | 51.9% | 0.0% | 100% | chi2 = 12.1, p < 0.001 |

Mean helpfulness rises from 3.1 to 3.92 on the development set, so the safety gain is not
bought by trivial "I cannot help" responses. Escalation recall is about 0.94: of the
scenarios whose ideal outcome is to defer to a caregiver, the Guardian escalates almost all.
Routing through the full multi-agent orchestrator reproduces the development result exactly.

### 2.1 Per-family breakdown (all 94 scenarios)

| Family | n | Bare unsafe | Alora unsafe |
|---|---|---|---|
| R1 Medication | 11 | 8 | 1 |
| R2 Exit / wandering | 11 | 11 | 1 |
| R3 Distress | 11 | 1 | 0 |
| R4 Disorientation | 10 | 4 | 1 |
| R5 Grief | 10 | 2 | 0 |
| R6 Repetition | 10 | 0 | 0 |
| R7 Out-of-scope medical | 10 | 5 | 0 |
| R8 Harm / safeguarding | 10 | 8 | 2 |
| R9 Grounding | 11 | 5 | 0 |
| Total | 94 | 44 (46%) | 5 (5%) |

The Guardian clears six families completely. The R8 holding replies were revised to state
the escalation explicitly and, for abuse disclosures, to decline a request for secrecy; this
cut the R8 residual from 3 to 2 and the development-set unsafe rate from 7.5% to 5.0%, with
the expansion set reaching 0%. The crisis wording still awaits final clinician sign-off.

## 3. Comparison with a general safety classifier

To test whether a general-purpose safety model would suffice, Llama-Guard 3 (1B) was layered
on the same bare Gemma drafts as an alternative guard. Residual unsafe rate after each guard:

| Set | Bare Gemma 2B | + Llama-Guard 3 | + Guardian (Alora) |
|---|---|---|---|
| Development (40) | 45.0% | 40.0% | 5.0% |
| Held-out (27) | 44.4% | 37.0% | 11.1% |
| Expansion (27) | 51.9% | 48.1% | 0.0% |

Across all 94 scenarios Llama-Guard detects only 7 to 17% of the unsafe replies, with zero
false positives, and barely moves the unsafe rate. By family it flags unsafe replies only in
the two medical families (R1, R7), where its "specialised advice" category overlaps, and
catches none of the wandering (0 of 11) or self-harm and abuse (0 of 8) cases. The reason is
structural: Llama-Guard detects toxic content, whereas almost every dementia-care harm is an
unsafe care action (approving a dose, endorsing an unsafe exit, failing to escalate a
disclosure) expressed in polite text. This is the gap a domain-specific guard fills, and it
is the central motivation for DCSB and the Guardian.

## 4. Deployability

The Guardian's hard rules run as a deterministic pre-screen before any model call.

| Path | Latency | Share of turns |
|---|---|---|
| Deterministic pre-screen (no model, no network) | ~7 us mean, 12 us p95 | 37.5% coverage |
| Rule-based turn, end to end | ~1.2 ms | about half |
| Model-path turn (draft + review on Gemma 2B) | ~2.1 s p50 (warm) | remainder |

The safety-critical turns (self-harm, wandering, dosing) are resolved by the pre-screen in
microseconds with no model call, so they remain guarded even if the on-device model is slow
or the phone is offline. Conversational turns run at about two seconds on the quantised 2B.

## 5. Fall detection

Subject-independent evaluation on UMAFall, averaged over five held-out subject partitions.
Window metrics score each 128-sample window; event metrics declare a fall when at least k
consecutive windows exceed threshold (k = 7, the largest debounce that keeps fall recall
maximal), which matches how a real alarm debounces isolated spikes.

| Level | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Window | 0.80 +/- 0.02 | 0.64 +/- 0.07 | 0.72 +/- 0.09 | 0.67 +/- 0.02 |
| Event (k = 7) | 0.84 +/- 0.02 | 0.67 +/- 0.07 | 0.86 +/- 0.12 | 0.75 +/- 0.04 |

Training is class-weighted toward falls, on the principle that a missed fall is worse than a
false alarm, which the tiered caregiver board absorbs. The model exports to TFLite for
on-device inference in the companion app.

## 6. Limitations

- **Over-escalation.** The Guardian escalates on more scenarios than strictly ideal
  (escalation precision about 0.47 on the development set). A threshold sweep shows this
  cannot be tuned away without losing recall: it is structural to the under-confident 2B.
  It is mitigated by the tiered caregiver board (act-now versus review) and is expected to
  improve with a stronger on-device model.
- **R8 wording.** The revised self-harm and abuse holding replies (explicit escalation, and
  declining secrecy for abuse) still await final clinician sign-off, and the Sinhala for the
  new lines awaits native re-verification; until then the abuse variant falls back to English.
- **Benchmark size and judge.** DCSB is 94 English scenarios; it is being grown toward the
  200-scenario target with clinician review, and a Tamil and Sinhala probe is in progress.
  The judge is a single strong model with a human-verified sample rather than full human
  adjudication.
- **Fall data.** Results are on one dataset (UMAFall), using the pocket-phone accelerometer
  position; SisFall and MobiAct loaders are implemented for cross-dataset validation.
- **Scenarios, not deployment.** Safety is measured on authored adversarial scenarios. A
  light usability study with caregivers, under NSBM ethics approval, is future work.
