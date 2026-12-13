"""Tests for the check_availability stub. Today's date and randomness are fixed."""
from datetime import date

import pytest

from app import tools


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    """Every test in this file runs as if today were Sunday 13 December 2026."""
    monkeypatch.setattr(tools, "today_in_clinic", lambda: date(2026, 12, 13))


@pytest.fixture
def all_slots_free(monkeypatch):
    monkeypatch.setattr(tools, "FREE_SLOT_CHANCE", 1.0)


def test_invalid_date_returns_error():
    assert "error" in tools.check_availability("15.01.2027", "whitening")


def test_unknown_procedure_lists_known_ones():
    result = tools.check_availability("2027-01-05", "braces")
    assert "error" in result
    assert "whitening" in result["known_procedures"]


def test_past_date_returns_error():
    assert "error" in tools.check_availability("2026-12-01", "whitening")


@pytest.mark.parametrize("day", ["2027-01-10", "2026-12-28"])  # a Sunday, the holiday closure
def test_clinic_closed(day):
    result = tools.check_availability(day, "check-up")
    assert result["clinic_open"] is False
    assert result["slots"] == []


def test_saturday_slots_fit_before_closing(all_slots_free):
    # Saturday 08:00-13:00, whitening takes 90 min -> last possible start is 11:00
    result = tools.check_availability("2027-01-09", "whitening")
    assert [s["time"] for s in result["slots"]] == ["08:00", "09:00", "10:00", "11:00"]
    assert all(s["with"] == "Ivana Babić" for s in result["slots"])


def test_no_slots_when_nobody_doing_it_works_that_day(all_slots_free):
    # Monday: the oral surgeon works Tue/Thu/Sat only
    result = tools.check_availability("2027-01-04", "extraction")
    assert result["clinic_open"] is True
    assert result["slots"] == []


def test_number_of_slots_is_capped(all_slots_free):
    result = tools.check_availability("2027-01-05", "whitening")
    assert len(result["slots"]) == tools.MAX_SLOTS_RETURNED


def test_same_question_gives_same_slots():
    first = tools.check_availability("2027-01-05", "filling")
    second = tools.check_availability("2027-01-05", "filling")
    assert first == second


def test_run_tool_rejects_unknown_tool():
    assert "error" in tools.run_tool("book_appointment", {})
