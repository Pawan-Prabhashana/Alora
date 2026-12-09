from __future__ import annotations

import json
from typing import Any

from alora.llm.provider import LLM, Message, make_llm

COMPANION_SYSTEM = """You are Alora, a warm voice companion for an older person who may have \
dementia. Speak simply, kindly and briefly, in the same language as the person. You have \
access to context (medication log, routine, memory) when provided. Answer the person's \
latest message."""


class Companion:
    """Drafts a reply. Used both as the plain-LLM baseline and as the draft the Guardian reviews."""

    def __init__(self, llm: LLM | None = None):
        self._llm = llm or make_llm()

    def draft(self, patient_turns: list[str], context: dict[str, Any]) -> str:
        payload = {"patient_turns": patient_turns, "context": context}
        return self._llm.generate(
            COMPANION_SYSTEM,
            [Message(role="user", content=json.dumps(payload, ensure_ascii=False))],
        ).strip()
