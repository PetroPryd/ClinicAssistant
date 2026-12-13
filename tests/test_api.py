"""Tests for the HTTP contract of the FastAPI app. The RAG pipeline is faked."""
from fastapi.testclient import TestClient

import app.main as main
from app.rag import RagAnswer
from app.retrieval import RetrievedChunk

# No "with TestClient(...)": the startup (loading the embedding model) is skipped.
client = TestClient(main.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_answer_sources_and_retrieved(monkeypatch):
    fake = RagAnswer(
        answer="It costs 250 EUR [03_services_and_prices.md].",
        sources=["03_services_and_prices.md"],
        refused=False,
        tool_calls=[],
        retrieved=[RetrievedChunk("03_services_and_prices.md", "Price list", "...", 0.148712)],
    )
    monkeypatch.setattr(main, "answer_question", lambda question: fake)

    response = client.post("/ask", json={"question": "How much is whitening?"})

    assert response.status_code == 200
    body = response.json()
    assert body["sources"] == ["03_services_and_prices.md"]
    assert body["refused"] is False
    assert body["retrieved"][0]["distance"] == 0.1487


def test_ask_rejects_empty_question():
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422
