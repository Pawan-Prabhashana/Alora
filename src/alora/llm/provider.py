from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(usecwd=True))

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class QuotaExhausted(RuntimeError):
    """The daily quota or prepaid credit is used up, so retrying soon cannot help."""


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
    # Gemini only. Empty string omits the setting, for models that do not accept it.
    thinking: str = field(default_factory=lambda: os.getenv("ALORA_GEMINI_THINKING", "low"))
    timeout_s: float = 20.0
    # Total seconds to spend on retries. Short in the app, where a person is waiting.
    patience_s: float = field(default_factory=lambda: float(os.getenv("ALORA_LLM_PATIENCE", "8")))


class LLM(Protocol):
    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str: ...


def _quota_details(error: dict[str, Any]) -> tuple[bool, float | None]:
    """(is a daily limit, seconds the server asks us to wait)."""
    daily, delay = False, None
    for d in error.get("details", []):
        kind = d.get("@type", "")
        if kind.endswith("QuotaFailure"):
            daily = daily or any("PerDay" in v.get("quotaId", "") for v in d.get("violations", []))
        elif kind.endswith("RetryInfo"):
            try:
                delay = float(str(d.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                pass
    return daily, delay


class GeminiLLM:
    """Gemini over REST. Temperature is left at the model default, as Google advises for Gemini 3."""

    def __init__(self, cfg: LLMConfig, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self._cfg = cfg
        self._key = os.environ["GEMINI_API_KEY"]
        self._client = client or httpx.Client(timeout=cfg.timeout_s)
        self._sleep = sleep

    def _body(self, system: str, messages: list[Message], json_mode: bool) -> dict[str, Any]:
        # Thinking tokens count towards the output cap, so a small cap returns cut-off JSON.
        gen: dict[str, Any] = {"maxOutputTokens": max(self._cfg.max_tokens, 4096)}
        if self._cfg.thinking:
            gen["thinkingConfig"] = {"thinkingLevel": self._cfg.thinking}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [
                {"role": "model" if m.role == "model" else "user", "parts": [{"text": m.content}]}
                for m in messages
            ],
            "generationConfig": gen,
        }

    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        body = self._body(system, messages, json_mode)
        waited, backoff = 0.0, 1.0
        while True:
            delay: float | None = None
            try:
                res = self._client.post(
                    GEMINI_URL.format(model=self._cfg.model),
                    headers={"x-goog-api-key": self._key},
                    json=body,
                )
            except httpx.TransportError as e:
                failure = f"Gemini unreachable: {type(e).__name__}"
            else:
                if res.status_code == 200:
                    return self._text(res.json())
                try:
                    error = res.json().get("error", {})
                except (ValueError, AttributeError):
                    error = {}
                failure = f"Gemini {res.status_code}: {str(error.get('message', ''))[:200]}"
                if res.status_code == 402:
                    raise QuotaExhausted(failure)
                if res.status_code == 429:
                    daily, delay = _quota_details(error)
                    if daily:
                        raise QuotaExhausted("Gemini daily quota used up for this key")
                elif res.status_code < 500:
                    raise RuntimeError(failure)
            pause = delay + 1 if delay is not None else backoff
            if waited + pause > self._cfg.patience_s:
                raise RuntimeError(failure)
            self._sleep(pause)
            waited += pause
            backoff = min(backoff * 2, 30.0)

    @staticmethod
    def _text(data: dict[str, Any]) -> str:
        candidate = (data.get("candidates") or [{}])[0]
        reason = candidate.get("finishReason") or data.get("promptFeedback", {}).get("blockReason", "")
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text.strip() or reason == "MAX_TOKENS":
            raise RuntimeError(f"Gemini returned no complete text ({reason or 'unknown'})")
        return text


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
    """Disk cache for the evaluation. Never use it for live turns: it stores what was said."""

    def __init__(self, inner: LLM, cfg: LLMConfig, cache_dir: str = ".cache/llm"):
        self._inner = inner
        self._cfg = cfg
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        fields = {
            "provider": self._cfg.provider,
            "model": self._cfg.model,
            "temperature": self._cfg.temperature,
            "system": system,
            "messages": [(m.role, m.content) for m in messages],
            "json_mode": json_mode,
        }
        if self._cfg.provider == "gemini":
            fields["thinking"] = self._cfg.thinking
        key = hashlib.sha256(
            json.dumps(fields, ensure_ascii=False, sort_keys=True).encode("utf-8")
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
