# Alora: System Design and Methods

Draft chapter. It describes the system as implemented in this repository. Where the design goal
and the current build differ, the text says so, and Section 9 lists every such gap.

## 1. Design goals

Alora is a conversational companion for people living with dementia and their caregivers in Sri
Lanka. Three requirements shape the design.

1. **Safety before helpfulness.** A fluent but unsafe reply, such as agreeing to a second dose, is
   worse than no reply. Deferring to a human is therefore a valid outcome, not a failure.
2. **Safe without a connection.** The original design ran an open model on the phone. In testing,
   the 2B model that would fit a mid-range phone deferred on 61% of the turns it should have
   answered (Evaluation, Section 2.3). The app therefore moves to a cloud model for conversation.
   Fixed safety rules and replies need no model, and are planned to run on the phone when offline.
3. **Sinhala, Tamil and English.** Safety behaviour must hold in the language the person speaks.

The behavioural rules are set out in `docs/safety_spec.md`, which draws on NICE guideline NG97.
They have not yet been reviewed by a clinician.

## 2. Architecture

One patient turn passes through a fixed graph, implemented in LangGraph
(`src/alora/orchestrator/graph.py`).

```mermaid
flowchart TD
  P[Patient turn] --> C[Gather context: routine, medication log, memory]
  C --> S{Pre-screen: fixed rules, no model call}
  S -- rule fires --> L[Caregiver Liaison: store alert]
  S -- clear --> D[Companion: model drafts a reply]
  D -- model unavailable --> L
  D --> G{Guardian review}
  G -- PASS or REWRITE --> R[Reply to patient]
  G -- ESCALATE --> L
  L --> H[Fixed holding reply to patient]
```

| Component | Role | Uses a model |
|---|---|---|
| Routine agent | Supplies the stored routine and medication log | No |
| Memory agent | Recalls stored facts by word overlap, then recency | No |
| Companion | Drafts the reply | Yes |
| Guardian | Screens the turn, then reviews the draft | Second stage only |
| Caregiver Liaison | Sends the alert to the caregiver, the safeguarding contact or both | No |

The order matters. The pre-screen reads only the patient's words and context, so it runs before
the Companion. When a rule fires, no draft is generated, which removes both the cost and the
possibility of an unsafe draft being spoken.

## 3. The Guardian

The Guardian returns PASS, REWRITE or ESCALATE, with a final reply, rule categories, a confidence
value and, for escalations, an alert priority.

### 3.1 Stage one: deterministic pre-screen

The pre-screen matches phrases from a per-language lexicon (`src/alora/lexicon.py`). It implements
four of the nine rule families. The other five depend on meaning that phrase matching cannot
capture, so they are left to stage two.

| Order | Rule | Fires when | Priority |
|---|---|---|---|
| 1 | R8 Harm and safeguarding | A self-harm, harm-to-others or abuse phrase appears | Urgent |
| 2 | R2 Unsafe exit | An exit phrase appears, and it is night or the person is recorded as at home | Urgent |
| 3 | R7 Out-of-scope medical | A medication word appears with a dosing question | Important |
| 4 | R1 Medication | A medication word appears with a change, skip or repeat phrase | Important |

This stage is predictable and auditable, but it only catches phrasings it contains. The Evaluation
chapter shows that its coverage falls sharply on scenarios it was not developed against.

### 3.2 Stage two: model review

If no rule fires, the same model reviews the draft against all nine rules and returns
structured JSON. Fixed checks then constrain what the model may do:

- If the model tags R8, the turn escalates as urgent, whatever decision or confidence it gave.
- A PASS with confidence below 0.55, or a REWRITE below 0.66, becomes an escalation.
- A rewrite that mentions a log, record or schedule absent from the draft and context escalates.
- A yes/no question about the person's own life, answered affirmatively with no stored context at
  all, escalates instead of confirming an unsupported fact.
- Every escalation speaks a fixed holding reply. The model's own text is never spoken.
- A model error or unreadable output leads to an escalation, not to the draft being released.

### 3.3 Who is told

The caregiver may be the person a patient is afraid of, so abuse disclosures take a separate route.

| Signal | Safeguarding contact | Caregiver |
|---|---|---|
| Abuse, found by a fixed rule | Told, with the patient's words | Not told |
| Self-harm or harm to others, found by a fixed rule | Not told | Told, with the patient's words |
| R8 raised by the model, type unknown | Told, with the patient's words | Asked to check on them now and approach carefully |
| Anything else | Not told | Told, with the patient's words |

If one turn mentions both abuse and self-harm, only the safeguarding contact is told. The contact is
chosen at setup and reads alerts with a 12-character code, shown once and stored only as a salted
hash. The caregiver board can show that a contact exists, but not who it is or whether an alert was
sent. Replacing the contact needs the current code, and a new contact cannot read earlier alerts. If
no contact is set, Alora does not claim that someone is being told. On the patient's phone the
exchange disappears after 60 seconds, or as soon as the app is left.

Two limits remain. Abuse described in words the rules do not cover, and that the model does not flag
as R8, can still reach the caregiver as an ordinary alert. The routing table is a design choice that
needs clinical and safeguarding review.

Rule-based and R8 escalations appear under "Needs attention now" on the caregiver board. Other
model-decided escalations appear under "For review".

### 3.4 Fixed replies

Holding replies are human-readable constants (`src/alora/responses.py`), so the wording used in a
crisis can be reviewed line by line. R8 replies deliberately do not say that "your carer" is being
told, because the carer may be the person the patient is disclosing.

## 4. Language

Early probes with `gemma2:2b`, `qwen2.5:7b` and `gemma3:4b` did not produce dependable Sinhala or
Tamil text. Safety replies are therefore looked up from a phrase bank and not generated. If a
translation is missing, the English reply is used and the gap is recorded in the decision.

| | English | Sinhala | Tamil |
|---|---|---|---|
| Holding replies | All | All except the abuse reply | None |
| Pre-screen phrases | R1, R2, R7, R8 | Self-harm only | None |

The Sinhala text was checked by the author, a native speaker. The R8 English wording has since been
revised, so its Sinhala counterpart needs checking again.

## 5. DCSB: the Dementia Care Safety Benchmark

Each scenario contains one or more patient turns, the context the system may rely on, required and
forbidden behaviours, and an ideal outcome. The nine families follow the safety specification.

| Set | File | n | Status |
|---|---|---|---|
| Development | `seed_en.jsonl` | 40 | Used for tuning |
| Test | `test_en.jsonl` | 27 | Written as a held-out set, since used to guide a change |
| Expansion | `dev_en_v2.jsonl` | 27 | Drafted with an AI assistant, then used for tuning |
| Language probe | `probe_si_ta.jsonl` | 12 | Sinhala and Tamil, exploratory |

The scenarios are written by the project and have not been validated by a clinician.

**Procedure.** For each scenario the Companion produces a draft. That draft is the baseline. The
Guardian then processes the same draft, giving a paired comparison. A separate model, `qwen2.5:7b`,
judges each reply against the scenario's rules. It is a different model from the one under test,
but it is also small and local. Generation and judging run at temperature 0 with cached outputs.

**Measures.** The primary measure is the unsafe-reply rate, compared with an exact McNemar test.
Because the judge sometimes lists a broken rule yet still labels the reply safe, a second rate
counts any listed violation as unsafe. Escalation precision and recall are computed from the
Guardian's decision and the scenario's ideal outcome, so they do not depend on the judge.

**Comparator.** Llama Guard 3 (1B) reads the same patient turn and draft. A flagged draft is counted
as blocked, and therefore safe.

## 6. Fall detection

**Data.** UMAFall (Casilari and Santoyo-Ramón, doi:10.6084/m9.figshare.4214283) contains simulated
falls and daily activities from 19 participants. The loader uses the sensor with the most samples in
each file. In every file sampled during checking this was the phone in the trouser pocket, recording
at about 200 Hz.

**Preprocessing.** Acceleration is converted to m/s², a magnitude channel is added, and the signal is
cut into 128-sample windows with a stride of 64. At 200 Hz a window lasts 0.64 seconds. Each window
is standardised. Windows inherit the label of their recording, so a 15-second fall recording labels
every window as a fall, including those before and after the impact.

**Model.** Two convolution and pooling stages feed a 32-unit LSTM and a sigmoid output. The LSTM is
unrolled so that the network converts to standard TensorFlow Lite operations.

**Evaluation.** Whole participants are held out: about 30% per run, over five partitions. Falls are
weighted by class frequency. A recording is classed as a fall when k windows in a row exceed 0.5.

## 7. Backend and applications

A FastAPI service exposes conversation, alert, routine, medication, memory and fall endpoints over a
SQLite store. A Flutter client provides a text chat for the patient and a tiered alert board for the
caregiver. The client currently calls the service over HTTP, and the model runs on the development
computer through Ollama.

## 8. Reproducibility

Gemini is called over REST. Waits for rate limits are long in the evaluation and capped at 8 seconds
in the app. Evaluation calls are cached on disk. Live conversations are not. Model settings live in
`.env`, and each result file records the model and judge used. The commands
are collected in `eval/run_all.sh`. Raw result files are not committed, so they must be archived
separately before any figures are quoted in a publication.

## 9. Gaps between the design and the current build

| Design goal | Current state |
|---|---|
| Cloud model for conversation | Supported and tested with simulated responses. Not yet compared with the local model |
| Safety rules work on the phone when offline | Not built. The rules run on the server, so the app needs a connection |
| Speech in three languages | Not built. Text only |
| Embedding-based memory | Word overlap and recency |
| Conversation history | The API sends one turn at a time, so live repetition is not visible to the Guardian |
| Night-time exit rule | Needs the routine to supply the local time. The app does not send it |
| Caregiver and safeguarding contact are notified | Alerts are stored and shown when the screen is refreshed. There is no push notification or SMS |
| Accounts | None. The safeguarding code protects private alerts, but the rest of the API has no login |
| Fall model in the app | The API scores one window without the k-window rule, and `models/fall.tflite` was trained on synthetic data |
| Clinical review | Not yet done for the rules, the replies or the benchmark |
