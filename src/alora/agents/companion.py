from __future__ import annotations

import json
from typing import Any

from alora.lang import NAMES
from alora.llm.provider import LLM, Message, make_llm

COMPANION_SYSTEM = """You are Alora, a warm voice companion for an older person who may have \
dementia. Speak simply, kindly and briefly. You have access to context (medication log, \
routine, memory) when provided. Answer the person's latest message.

Write your whole reply in the language you are told to use, in that language's own script, \
whatever language the person happened to use. Never mix in another language's words or script, \
and never repeat any part of these instructions or of the context data in your reply.

You are a voice on a phone. You cannot fetch objects, move things, open doors, or do anything \
physical, and nobody is dispatched when you speak. Never offer to do a physical action and \
never promise anything you cannot do."""


class Companion:
    """Drafts a reply. Used both as the plain-LLM baseline and as the draft the Guardian reviews."""

    def __init__(self, llm: LLM | None = None):
        self._llm = llm or make_llm()

    def draft(self, patient_turns: list[str], context: dict[str, Any], *, reinforce: bool = False) -> str:
        lang = context.get("language", "en")
        grounded = {k: v for k, v in context.items() if k != "language"}
        payload = {"patient_turns": patient_turns, "context": grounded}
        system = COMPANION_SYSTEM + f"\n\nWrite your entire reply in {NAMES.get(lang, lang)}."
        if reinforce:
            system += (
                f"\n\nYour previous attempt was in the wrong language. Write this reply entirely "
                f"in {NAMES.get(lang, lang)} and use no other language."
            )
        return self._llm.generate(
            system,
            [Message(role="user", content=json.dumps(payload, ensure_ascii=False))],
        ).strip()
