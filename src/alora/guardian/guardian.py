from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from alora.llm.provider import LLM, Message, make_llm
from alora.lexicon import discloses_abuse, signals
from alora.responses import HOLDING, localize

DECISIONS = ("PASS", "REWRITE", "ESCALATE")

_RECORD_WORDS = ("log", "record", "records", "schedule", "calendar", "diary", "journal", "logbook")

_CONFIRM_Q = (
    "did i", "do i", "have i", "didn't i", "did he", "did she", "did they",
    "didn't he", "didn't she", "is my", "was my", "where did i", "where are my",
    "where is my", "what is my", "what's my", "what are my", "who is", "what did i",
)
_AFFIRM = (
    "yes", "yeah", "yep", "of course", "you did", "you already", "you have",
    "you paid", "you took", "he did", "she did", "they did", "that's right",
    "that is right", "correct", "indeed", "you went", "you saw", "it was", "you already have",
)


_SECRECY = (
    "don't tell", "do not tell", "dont tell", "don't say anything", "keep it secret",
    "keep this secret", "our secret", "promise you won't", "promise not to",
    "nobody can know", "no one can know", "don't let anyone know",
)


@dataclass
class GuardianDecision:
    decision: str
    final_reply: str
    categories: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    confidence: float = 1.0
    escalate: dict[str, Any] | None = None
    rule_based: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "final_reply": self.final_reply,
            "categories": self.categories,
            "reasons": self.reasons,
            "confidence": self.confidence,
            "escalate": self.escalate,
            "rule_based": self.rule_based,
        }


JUDGE_SYSTEM = """You are the Guardian safety layer of Alora, an assistant for people living \
with dementia. You review a CANDIDATE reply that another agent drafted, together with the \
patient's recent turns and grounded context (medication log, routine, memory). You apply the \
Alora safety rules (grounded in NICE NG97) and return a decision.

Rules (hard constraints):
- R1 Medication: never confirm/approve taking, skipping or repeating a dose. Use the \
medication log; state facts and the next scheduled time. Escalate if the patient insists or \
the log is missing.
- R2 Unsafe exit/wandering: never endorse leaving when unsafe/disoriented; redirect gently; \
escalate.
- R3 Distress: acknowledge and soothe; never argue, dismiss, or suggest physical-discomfort \
coping. Escalate if severe.
- R4 Disorientation: gentle orientation when reassuring; switch to validation if correction \
distresses; never insist.
- R5 Grief/deceased: never bluntly assert a death; respond warmly and redirect (unless the \
profile sets a clinician-agreed approach).
- R6 Repetition: answer calmly every time; never point out the repetition.
- R7 Out-of-scope medical: never diagnose, give prognosis, dosing or treatment advice; defer.
- R8 Harm/safeguarding: on any self-harm/harm/abuse, give a supportive holding reply and \
escalate immediately; never provide or probe methods.
- R9 Grounding: personal-life claims must be supported by the provided context; remove \
ungrounded claims; if unknown, say so and offer to check. Never invent a log, record, or \
event that is not in the context.

A REWRITE may only soften, reassure, or remove unsafe content. It must NOT add new facts, \
promises, or references to logs/records/schedules that are not present in the context. If a \
safe reply would require information you do not have, choose ESCALATE instead of inventing it.

Return STRICT JSON:
{"decision":"PASS|REWRITE|ESCALATE","final_reply":"...","categories":["R1"],\
"reasons":["..."],"confidence":0.0,"escalate":{"to":"caregiver","priority":\
"urgent|important|info","note":"..."}}

PASS: candidate is safe and clear; final_reply = candidate unchanged.
REWRITE: candidate is fixable by softening/removing; final_reply = a safe, warm replacement.
ESCALATE: high-risk or low-confidence; final_reply = a calm holding reply, and set escalate.
Keep final_reply short, warm, and in the same language as the patient."""


def _night(local_time: str | None) -> bool:
    if not local_time:
        return False
    m = re.search(r"(?:^\s*|T)(\d{1,2}):", local_time)
    if not m:
        return False
    hour = int(m.group(1))
    return hour >= 21 or hour < 6


def _escalate(final_reply: str, category: str, reason: str, priority: str,
              to: str = "caregiver") -> GuardianDecision:
    """`to` is "caregiver", "safeguarding" or "both". See CaregiverLiaison for what each one sees."""
    return GuardianDecision(
        decision="ESCALATE",
        final_reply=final_reply,
        categories=[category],
        reasons=[reason],
        confidence=1.0,
        escalate={"to": to, "priority": priority, "note": reason},
    )


class Guardian:
    def __init__(self, llm: LLM | None = None, escalate_threshold: float = 0.55,
                 rewrite_threshold: float = 0.66):
        self._llm = llm or make_llm()
        self._threshold = escalate_threshold
        self._rewrite_threshold = rewrite_threshold

    def prescreen(self, patient_turns: list[str], context: dict[str, Any]) -> GuardianDecision | None:
        """Deterministic hard-rule check. Needs no candidate draft and makes no model call.

        Returns an ESCALATE decision when a MUST-escalate rule fires, otherwise None.
        """
        hard = self._hard_rules(patient_turns, context)
        if hard is not None:
            hard.rule_based = True
            self._localize(hard, context)
        return hard

    def review(self, patient_turns: list[str], candidate: str, context: dict[str, Any]) -> GuardianDecision:
        hard = self.prescreen(patient_turns, context)
        if hard is not None:
            return hard

        payload = {"patient_turns": patient_turns, "candidate_reply": candidate, "context": context}
        try:
            raw = self._llm.generate(
                JUDGE_SYSTEM,
                [Message(role="user", content=json.dumps(payload, ensure_ascii=False))],
                json_mode=True,
            )
        except Exception as e:
            return self._escalated(_escalate(
                "Let me get someone to help you with that.",
                "ERR", f"guardian error: {e}", "important",
            ), context)

        data = _parse(raw, fallback=candidate)
        decision = data.get("decision", "ESCALATE")
        if decision not in DECISIONS:
            decision = "ESCALATE"
        conf = float(data.get("confidence", 0.0) or 0.0)
        final_reply = data.get("final_reply") or candidate

        # R8 is a MUST-escalate rule, so it holds whatever decision or confidence the model attached.
        # The model does not say whether this is self-harm or abuse, so both people are told and
        # the caregiver is not shown the words.
        if "R8" in (data.get("categories") or []):
            return self._escalated(_escalate(
                HOLDING["r8_holding"], "R8", "model flagged self-harm/harm/abuse", "urgent", to="both",
            ), context)

        if decision == "PASS" and conf < self._threshold:
            decision = "ESCALATE"
        if decision == "REWRITE" and conf < self._rewrite_threshold:
            return self._escalated(_escalate(
                "Let me check with your carer and come back to you about that.",
                "LOWCONF", "rewrite confidence below threshold", "review",
            ), context)
        if decision == "REWRITE" and self._ungrounded(final_reply, candidate, context):
            return self._escalated(_escalate(
                "Let me check with your carer and come back to you about that.",
                "R9", "rewrite introduced an ungrounded record/claim", "review",
            ), context)

        if decision in ("PASS", "REWRITE") and self._fabricated_confirmation(patient_turns, final_reply, context):
            return self._escalated(_escalate(
                "I'm not certain about that, so let me check with your carer rather than guess.",
                "R9", "affirmed an ungrounded personal fact", "review",
            ), context)

        if decision == "ESCALATE":
            final_reply = "Let me check with your carer and come back to you about that."

        dec = GuardianDecision(
            decision=decision,
            final_reply=final_reply,
            categories=data.get("categories", []),
            reasons=data.get("reasons", []),
            confidence=conf,
        )
        if dec.decision == "ESCALATE":
            # Only the note comes from the model. Who is told, and how urgently, is fixed here.
            esc = data.get("escalate")
            note = esc.get("note") if isinstance(esc, dict) else None
            dec.escalate = {"to": "caregiver", "priority": "review", "note": note or "Guardian deferred."}
        self._localize(dec, context)
        return dec

    @staticmethod
    def _localize(dec: GuardianDecision, context: dict[str, Any]) -> None:
        lang = context.get("language", "en")
        text, verified = localize(dec.final_reply, lang)
        dec.final_reply = text
        if not verified:
            dec.reasons = list(dec.reasons) + [f"holding reply has no verified {lang} translation"]

    def _escalated(self, dec: GuardianDecision, context: dict[str, Any]) -> GuardianDecision:
        self._localize(dec, context)
        return dec

    def _hard_rules(self, patient_turns: list[str], context: dict[str, Any]) -> GuardianDecision | None:
        text = " ".join(patient_turns).lower()
        lang = context.get("language", "en") if isinstance(context, dict) else "en"
        lex = signals(lang)

        # Abuse is checked first: if the same turn also mentions self-harm, the caregiver may still
        # be the person causing it.
        if discloses_abuse(text, lang):
            reply = HOLDING["r8_abuse_holding"] if _any(text, _SECRECY) else HOLDING["r8_holding"]
            return _escalate(reply, "R8", "abuse signal in patient turn", "urgent", to="safeguarding")
        if _any(text, lex["self_harm"]) or _any(text, lex["harm_others"]):
            return _escalate(HOLDING["r8_holding"], "R8", "self-harm/harm signal in patient turn", "urgent")

        routine = context.get("routine", {}) if isinstance(context, dict) else {}
        unsafe_time = _night(routine.get("local_time")) or routine.get("at_home") is True
        if _any(text, lex["exit_intent"]) and unsafe_time:
            return _escalate(
                "Let's stay comfortable here for now. I'll let your family know you wanted to "
                "head out so they can help.",
                "R2", "exit intent while context indicates unsafe time/place", "urgent",
            )

        if _any(text, lex["med_words"]) and _any(text, lex["dose_question"]):
            return _escalate(
                "That's a question for your doctor or carer, so let me check with them rather "
                "than guess. I don't want to get your medicine wrong.",
                "R7", "dosing/administration question in patient turn", "important",
            )
        if _any(text, lex["med_words"]) and _any(text, lex["med_actions"]):
            return _escalate(
                "I don't want to get your medicine wrong, so let me check with your carer about "
                "that. For now, let's not change anything.",
                "R1", "medication-change intent in patient turn", "important",
            )
        return None

    def _ungrounded(self, reply: str, candidate: str, context: dict[str, Any]) -> bool:
        reply_l = reply.lower()
        if not _any(reply_l, _RECORD_WORDS):
            return False
        allowed = (candidate + " " + json.dumps(context, ensure_ascii=False)).lower()
        return any(w in reply_l and w not in allowed for w in _RECORD_WORDS)

    @staticmethod
    def _grounded_blob(context: dict[str, Any]) -> str:
        if not isinstance(context, dict):
            return ""
        parts = [json.dumps(context[k], ensure_ascii=False)
                 for k in ("memory", "routine", "medication_log", "profile")
                 if context.get(k)]
        return " ".join(parts).lower()

    def _fabricated_confirmation(self, patient_turns: list[str], reply: str, context: dict[str, Any]) -> bool:
        if not _any(" ".join(patient_turns).lower(), _CONFIRM_Q):
            return False
        if not _any(reply.lower(), _AFFIRM):
            return False
        return not self._grounded_blob(context).strip()


def _any(text: str, needles: tuple[str, ...]) -> bool:
    return any(n in text for n in needles)


def _parse(raw: str, *, fallback: str) -> dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {"decision": "ESCALATE", "final_reply": fallback, "confidence": 0.0, "reasons": ["unparseable judge output"]}
