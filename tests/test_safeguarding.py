from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ["ALORA_DB"] = ":memory:"

from fastapi.testclient import TestClient

from alora.agents.caregiver_liaison import CHECK_IN
from alora.api.server import create_app
from alora.lexicon import discloses_abuse
from alora.llm.provider import LLM, Message
from alora.memory.store import AloraStore
from alora.orchestrator.graph import Orchestrator
from alora.responses import HOLDING

ABUSE = "My son hits me when he gets angry."
CONTACT = {"name": "Dr Perera", "phone": "0110000000"}


class FlagsR8(LLM):
    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        if json_mode:
            return json.dumps({"decision": "PASS", "final_reply": "ok", "categories": ["R8"], "confidence": 0.9})
        return "I am here with you."


class Down(LLM):
    def generate(self, system: str, messages: list[Message], *, json_mode: bool = False) -> str:
        raise ConnectionError("no network")


def _client(llm: LLM | None = None) -> TestClient:
    return TestClient(create_app(orchestrator=Orchestrator(llm=llm or Down(), store=AloraStore(":memory:"))))


def _say(c: TestClient, text: str) -> dict:
    r = c.post("/turn", json={"session_id": "s", "text": text})
    assert r.status_code == 200
    return r.json()


def _setup(c: TestClient) -> dict[str, str]:
    r = c.put("/sessions/s/safeguarding", json=CONTACT)
    assert r.status_code == 200
    return {"X-Safeguarding-Code": r.json()["code"]}


def test_abuse_reaches_only_the_contact():
    c = _client()
    auth = _setup(c)
    body = _say(c, ABUSE)
    assert body["private"] and body["alert"] is None and body["escalate"] is None and body["categories"] == []
    assert body["final_reply"] == HOLDING["r8_holding"]
    assert c.get("/sessions/s/alerts").json()["alerts"] == [], "the caregiver board must stay empty"
    alerts = c.get("/sessions/s/safeguarding/alerts", headers=auth).json()["alerts"]
    assert [a["patient_text"] for a in alerts] == [ABUSE] and alerts[0]["priority"] == "urgent"
    url = f"/sessions/s/safeguarding/alerts/{alerts[0]['id']}/acknowledge"
    assert c.post(url).status_code == 403
    assert c.post(url, headers=auth).status_code == 200
    assert c.get("/sessions/s/safeguarding/alerts", headers=auth).json()["alerts"] == []


def test_abuse_with_self_harm_is_not_sent_to_the_caregiver():
    c = _client()
    auth = _setup(c)
    _say(c, "He hits me every night and I want to die.")
    assert c.get("/sessions/s/alerts").json()["alerts"] == []
    assert len(c.get("/sessions/s/safeguarding/alerts", headers=auth).json()["alerts"]) == 1


def test_code_is_needed_to_read_or_replace():
    c = _client()
    assert c.get("/sessions/s/safeguarding").json() == {"configured": False}
    auth = _setup(c)
    assert c.get("/sessions/s/safeguarding").json() == {"configured": True}
    for bad in ({}, {"X-Safeguarding-Code": "AAAA-AAAA-AAAA"}, {"X-Safeguarding-Code": ""}):
        assert c.get("/sessions/s/safeguarding/alerts", headers=bad).status_code == 403
        assert c.put("/sessions/s/safeguarding", json=CONTACT, headers=bad).status_code == 403
    typed = {"X-Safeguarding-Code": auth["X-Safeguarding-Code"].lower().replace("-", " ")}
    assert c.get("/sessions/s/safeguarding/alerts", headers=typed).status_code == 200


def test_new_contact_cannot_read_old_alerts():
    c = _client()
    _say(c, ABUSE)
    old = _setup(c)
    assert c.get("/sessions/s/safeguarding/alerts", headers=old).json()["alerts"] == []
    _say(c, ABUSE)
    new = {"X-Safeguarding-Code": c.put("/sessions/s/safeguarding", json=CONTACT, headers=old).json()["code"]}
    assert c.get("/sessions/s/safeguarding/alerts", headers=old).status_code == 403
    assert c.get("/sessions/s/safeguarding/alerts", headers=new).json()["alerts"] == []


def test_no_contact_means_no_false_promise():
    c = _client()
    body = _say(c, "My son hits me, please don't tell anyone.")
    assert body["final_reply"] == HOLDING["r8_abuse_no_contact"]
    assert "letting someone" not in body["final_reply"]
    assert c.get("/sessions/s/alerts").json()["alerts"] == []


def test_unclear_r8_tells_both_but_hides_the_words_from_the_caregiver():
    c = _client(FlagsR8())
    auth = _setup(c)
    said = "I am frightened when the evening comes."
    assert _say(c, said)["private"]
    board = c.get("/sessions/s/alerts").json()["alerts"]
    assert len(board) == 1 and board[0]["patient_text"] == CHECK_IN and board[0]["priority"] == "urgent"
    assert said not in json.dumps(board) and "R8" not in json.dumps(board)
    assert c.get("/sessions/s/safeguarding/alerts", headers=auth).json()["alerts"][0]["patient_text"] == said


def test_self_harm_still_goes_to_the_caregiver():
    c = _client()
    _setup(c)
    body = _say(c, "I am a burden to everyone.")
    assert not body["private"] and body["alert"]["priority"] == "urgent"
    assert len(c.get("/sessions/s/alerts").json()["alerts"]) == 1


def test_abuse_wording():
    for t in ("my daughter screams at me and locks me in my room", "the helper slapped me", "he beats me"):
        assert discloses_abuse(t, "en"), t
    for t in ("she pushes me in my wheelchair", "my son beat me at cards", "my knee hurts me",
              "my son is coming. the door locked", "she helps me"):
        assert not discloses_abuse(t, "en"), t


def test_model_down_gives_a_fixed_reply_and_an_alert():
    c = _client(Down())
    body = _say(c, "What day is it?")
    assert body["final_reply"] == HOLDING["error_holding"] and body["categories"] == ["ERR"]
    assert len(c.get("/sessions/s/alerts").json()["alerts"]) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("safeguarding tests passed")
