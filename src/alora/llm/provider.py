from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(usecwd=True))


@dataclass
class Message:
    role: str
    content: str


@dataclass
class LLMConfig:
    provider: str = field(default_factory=lambda: os.getenv("ALORA_PROVIDER", "gemini"))
    model: str = field(default_factory=lambda: os.getenv("ALORA_MODEL", "gemini-3.8-flash"))
    temperature: float = 0.3
    max_tokens: int = 1024


class LLM(Protocol):
    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str: ...


class GeminiLLM:
    def __init__(self, cfg: LLMConfig):
        import google.generativeai as genai

        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        self._genai = genai
        self._cfg = cfg

    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        model = self._genai.GenerativeModel(
            self._cfg.model,
            system_instruction=system,
            generation_config={
                "temperature": self._cfg.temperature,
                "max_output_tokens": self._cfg.max_tokens,
                **({"response_mime_type": "application/json"} if json_mode else {}),
            },
        )
        history = [{"role": "user" if m.role != "model" else "model", "parts": [m.content]} for m in messages]
        return model.generate_content(history).text


class OllamaLLM:
    def __init__(self, cfg: LLMConfig):
        import ollama

        self._client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
        self._cfg = cfg

    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        chat = [{"role": "system", "content": system}] + [
            {"role": "assistant" if m.role == "model" else "user", "content": m.content} for m in messages
        ]
        last_err: Exception | None = None
        for temp in (self._cfg.temperature, 0.0):
            try:
                resp = self._client.chat(
                    model=self._cfg.model,
                    messages=chat,
                    format="json" if json_mode else "",
                    options={
                        "temperature": temp,
                        "num_predict": self._cfg.max_tokens,
                        "repeat_penalty": 1.3,
                        "top_k": 40,
                        "seed": int(os.getenv("ALORA_SEED", "42")),
                    },
                )
                return resp["message"]["content"]
            except Exception as e:
                last_err = e
        raise last_err


class CachingLLM:
    def __init__(self, inner: LLM, cfg: LLMConfig, cache_dir: str = ".cache/llm"):
        self._inner = inner
        self._cfg = cfg
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        key = hashlib.sha256(
            json.dumps(
                {
                    "provider": self._cfg.provider,
                    "model": self._cfg.model,
                    "temperature": self._cfg.temperature,
                    "system": system,
                    "messages": [(m.role, m.content) for m in messages],
                    "json_mode": json_mode,
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        path = self._dir / f"{key}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        out = self._inner.generate(system, messages, json_mode=json_mode)
        path.write_text(out, encoding="utf-8")
        return out


def make_llm(cfg: LLMConfig | None = None, *, cache: bool = True) -> LLM:
    cfg = cfg or LLMConfig()
    if cfg.provider == "gemini":
        inner: LLM = GeminiLLM(cfg)
    elif cfg.provider == "ollama":
        inner = OllamaLLM(cfg)
    else:
        raise ValueError(f"unknown provider: {cfg.provider}")
    return CachingLLM(inner, cfg) if cache else inner
