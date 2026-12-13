"""Tests for the cybersecurity topic guardrail now enforced in the HTTP chat
pipeline (previously it lived only on the removed orchestrator path)."""
import pytest
from fastapi.testclient import TestClient

from core import guardrail


@pytest.fixture
def client():
    from server.app import app as server_app

    with TestClient(server_app) as c:
        yield c


@pytest.fixture(autouse=True)
def stub_llm(monkeypatch):
    async def fake_chat(messages, temperature=0.2, json_mode=False):
        return "This is a stub conversational reply from Fortis."

    async def fake_chat_stream(messages, temperature=0.2):
        yield "This is a stub conversational reply from Fortis."

    monkeypatch.setattr("core.routers.chat.chat", fake_chat)
    monkeypatch.setattr("core.routers.chat.chat_stream", fake_chat_stream)


def test_detection_matrix():
    assert guardrail.is_cybersecurity_related("what risks do you see?")
    assert guardrail.is_cybersecurity_related("review these firewall rules")
    assert guardrail.is_cybersecurity_related("is my data encrypted?")
    assert guardrail.is_cybersecurity_related("patch management policy")
    assert guardrail.is_cybersecurity_related("generate a report")
    assert not guardrail.is_cybersecurity_related("what should I cook for dinner?")
    assert not guardrail.is_cybersecurity_related("who won the game last night?")
    assert not guardrail.is_cybersecurity_related("hello")


def test_artifact_action_messages_are_in_scope():
    """Regression: the ingest confirmation tells users to "review" the
    attached artifact, so review/analyse verbs paired with an artifact noun
    must pass even when no single keyword family matches."""
    assert guardrail.is_cybersecurity_related("Review the attached code")
    assert guardrail.is_cybersecurity_related("Analyze this source file")
    assert guardrail.is_cybersecurity_related("review the script I uploaded")
    assert guardrail.is_cybersecurity_related("check this repo for issues")
    assert guardrail.is_cybersecurity_related("walk me through the attached policy")
    assert not guardrail.is_cybersecurity_related("Review my essay on poetry")
    assert not guardrail.is_cybersecurity_related("analyze the poem's meter")


def test_framework_shorthand_is_in_scope():
    """Regression: 'CIS v8.1' was refused because the gate only accepted
    'CIS Controls'; versioned names and ID formats must pass."""
    assert guardrail.is_cybersecurity_related("What can you tell about CIS v8.1?")
    assert guardrail.is_cybersecurity_related("CIS benchmarks for Windows Server")
    assert guardrail.is_cybersecurity_related("ISO/IEC 27001 Annex A controls")
    assert guardrail.is_cybersecurity_related("PCI DSS 4.0 requirements")
    assert guardrail.is_cybersecurity_related("SOC 2 Type II evidence")
    assert guardrail.is_cybersecurity_related("CVE-2024-1234 triage")
    assert guardrail.is_cybersecurity_related("CWE-79 mitigation")
    assert guardrail.is_cybersecurity_related("CMMC Level 2 readiness")
    assert guardrail.is_cybersecurity_related("COBIT governance objectives")


def test_non_latin_scripts_are_not_hard_refused():
    """The keyword list is English-only; CJK/Arabic input must not be
    keyword-refused (the persona handles those languages)."""
    assert guardrail.is_cybersecurity_related("请分析这个防火墙配置的风险")
    assert guardrail.is_cybersecurity_related("يرجى تحليل مخاطر الأمان")


def test_chat_refuses_offtopic(client, monkeypatch):
    eng_calls = []
    monkeypatch.setattr(
        "core.routers.chat.store.append_chat_message",
        lambda eid, role, content: eng_calls.append(role) or 1,
    )
    eng = client.post("/engagements", json={"client_name": "G Co", "engagement_name": "Guard"}).json()
    resp = client.post("/chat", json={"engagement_id": eng["id"], "message": "what's for dinner?"})
    assert resp.status_code == 200
    assert "cybersecurity advisory assistant" in resp.json()["reply"]
    assert eng_calls == ["user", "assistant"], "refusal turn is persisted too"


def test_stream_refuses_offtopic(client):
    eng = client.post("/engagements", json={"client_name": "G Co", "engagement_name": "Guard Stream"}).json()
    resp = client.post("/chat/stream", json={"engagement_id": eng["id"], "message": "tell me a joke"})
    assert resp.status_code == 200
    assert "cybersecurity advisory assistant" in resp.text


def test_inscope_message_skips_refusal(client):
    eng = client.post("/engagements", json={"client_name": "G Co", "engagement_name": "In Scope"}).json()
    resp = client.post("/chat", json={"engagement_id": eng["id"], "message": "what risks in my config?"})
    assert resp.status_code == 200
    assert resp.json()["reply"] == "This is a stub conversational reply from Fortis."


def test_model_wrong_refusal_is_retried(client, monkeypatch):
    calls = []

    async def refusing_chat(messages, temperature=0.2, json_mode=False):
        full = messages[-1]["content"]
        calls.append(full[:40])
        if "Do not refuse" in full:
            return "Here is the analysis you asked for."
        return "I'm Fortis, a cybersecurity advisory assistant. I can only help with security-related topics. Please ask a cybersecurity question."

    monkeypatch.setattr("core.routers.chat.chat", refusing_chat)
    eng = client.post("/engagements", json={"client_name": "G Co", "engagement_name": "Retry"}).json()
    resp = client.post("/chat", json={"engagement_id": eng["id"], "message": "analyze my firewall config for risks"})
    assert resp.status_code == 200
    assert resp.json()["reply"] == "Here is the analysis you asked for."
    assert len(calls) == 2, "one refusal triggers exactly one forced retry"


def test_stream_wrong_refusal_is_hidden_and_retry_persisted(client, monkeypatch):
    """A streamed wrong refusal must not reach the user: output is held while
    the reply could be a refusal, the forced retry is streamed instead, and
    the retried answer (not the refusal) is what gets persisted."""
    from core import store

    calls = []

    async def refusing_stream(messages, temperature=0.2):
        full = messages[-1]["content"]
        calls.append(full[:40])
        if "Do not refuse" in full:
            for piece in ("Here is ", "the streamed analysis."):
                yield piece
            return
        for piece in ("I'm Fortis, a cyber", "security advisory assistant. ",
                      "I can only help with security-related topics."):
            yield piece

    monkeypatch.setattr("core.routers.chat.chat_stream", refusing_stream)
    eng = client.post("/engagements", json={"client_name": "G Co", "engagement_name": "Stream Retry"}).json()
    resp = client.post("/chat/stream", json={"engagement_id": eng["id"], "message": "analyze my firewall config for risks"})
    assert resp.status_code == 200
    assert resp.text == "Here is the streamed analysis."
    assert len(calls) == 2
    turns = store.get_chat_history(eng["id"])
    assert [t["role"] for t in turns] == ["user", "assistant"]
    assert turns[-1]["content"] == "Here is the streamed analysis."


def test_stream_normal_answer_is_not_held_back():
    assert not guardrail.may_be_refusal_opening("The firewall config exposes")
    assert guardrail.may_be_refusal_opening("I'm Fort")
    assert guardrail.may_be_refusal_opening("")
    assert not guardrail.may_be_refusal_opening("I'm going to walk through")
