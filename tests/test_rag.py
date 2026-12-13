"""Tests for prompt building, citation checking and the refusal flag. Search and Claude are faked."""
from datetime import date

from app import rag
from app.llm import LLMResult, ToolCall
from app.retrieval import RetrievedChunk

PRICE_CHUNK = RetrievedChunk(
    source="03_services_and_prices.md",
    heading="Price list",
    content="In-office teeth whitening: 250 EUR",
    distance=0.15,
)


def test_extract_citations_keeps_only_retrieved_files_in_order():
    answer = "A [05_booking.md]. B [99_invented.md]. C [03_x.md]. D [05_booking.md]."
    assert rag.extract_citations(answer, {"03_x.md", "05_booking.md"}) == ["05_booking.md", "03_x.md"]


def test_format_sources_wraps_each_chunk_in_tags():
    text = rag.format_sources([PRICE_CHUNK])
    assert '<source file="03_services_and_prices.md" section="Price list">' in text
    assert "In-office teeth whitening: 250 EUR" in text


def test_system_prompt_contains_todays_date():
    assert "Sunday, 13 December 2026" in rag.build_system_prompt(date(2026, 12, 13))


def fake_pipeline(monkeypatch, llm_result: LLMResult) -> dict:
    """Replace search, today and Claude with fakes; return what Claude was sent."""
    sent: dict = {}

    def fake_complete(system, user_message, **kwargs):
        sent["system"], sent["user_message"] = system, user_message
        return llm_result

    monkeypatch.setattr(rag, "search", lambda question, k=5: [PRICE_CHUNK])
    monkeypatch.setattr(rag, "today_in_clinic", lambda: date(2026, 12, 13))
    monkeypatch.setattr(rag, "complete", fake_complete)
    return sent


def test_cited_answer_is_not_refused(monkeypatch):
    sent = fake_pipeline(monkeypatch, LLMResult(text="It costs 250 EUR [03_services_and_prices.md]."))
    result = rag.answer_question("How much is whitening?")
    assert result.sources == ["03_services_and_prices.md"]
    assert result.refused is False
    assert "<question>\nHow much is whitening?\n</question>" in sent["user_message"]


def test_answer_with_only_an_invented_citation_counts_as_refused(monkeypatch):
    fake_pipeline(monkeypatch, LLMResult(text="It costs 300 EUR [99_invented.md]."))
    result = rag.answer_question("How much is whitening?")
    assert result.sources == []
    assert result.refused is True


def test_tool_answer_without_citation_is_not_refused(monkeypatch):
    call = ToolCall(name="check_availability",
                    input={"date": "2027-01-05", "procedure": "whitening"},
                    output={"slots": [{"time": "09:00", "with": "Ivana Babić"}]})
    fake_pipeline(monkeypatch, LLMResult(text="09:00 is free with Ivana Babić.", tool_calls=[call]))
    result = rag.answer_question("Free whitening slots on 5 January?")
    assert result.refused is False
    assert result.tool_calls == [call]
