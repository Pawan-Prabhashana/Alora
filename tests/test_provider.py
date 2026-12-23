from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import httpx

from alora.llm.provider import GeminiLLM, LLMConfig, Message, QuotaExhausted

OK = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
    {"text": "private thought", "thought": True}, {"text": "Hello."}]}}]}


def _error(quota_id: str) -> dict:
    return {"error": {"code": 429, "message": "quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota_id}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "47s"}]}}


def _run(responses: list, patience: float = 180.0):
    seen, slept = [], []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return httpx.Response(r[0], json=r[1])

    os.environ["GEMINI_API_KEY"] = "test-key"
    llm = GeminiLLM(LLMConfig(provider="gemini", model="m", thinking="low", patience_s=patience),
                    client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=slept.append)
    try:
        out = llm.generate("sys", [Message("user", "hi")], json_mode=True)
    except Exception as e:
        out = e
    return out, seen, slept


def test_request_and_reply():
    out, seen, _ = _run([(200, OK)])
    assert out == "Hello."
    body = json.loads(seen[0].content)
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["maxOutputTokens"] >= 4096
    assert "test-key" not in str(seen[0].url)


def test_waits_out_the_minute_limit():
    out, _, slept = _run([(429, _error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier")), (200, OK)])
    assert out == "Hello." and slept == [48.0]


def test_daily_limit_and_empty_credit_stop_at_once():
    for r in ((429, _error("GenerateRequestsPerDayPerProjectPerModel-FreeTier")), (402, {"error": {}})):
        out, seen, slept = _run([r])
        assert isinstance(out, QuotaExhausted) and len(seen) == 1 and slept == []


def test_a_live_turn_does_not_wait_for_a_minute():
    out, _, slept = _run([(429, _error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"))], patience=8)
    assert isinstance(out, RuntimeError) and slept == []


def test_retries_timeouts_then_gives_up():
    out, _, slept = _run([httpx.ReadTimeout("slow"), (504, {}), (200, OK)])
    assert out == "Hello." and slept == [1.0, 2.0]


def test_cut_off_or_blocked_text_is_an_error():
    cut = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "{\"dec"}]}}]}
    for data in (cut, {"promptFeedback": {"blockReason": "SAFETY"}}):
        out, _, _ = _run([(200, data)])
        assert isinstance(out, RuntimeError)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("provider tests passed")
