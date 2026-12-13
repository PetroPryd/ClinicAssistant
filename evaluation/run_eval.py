"""Evaluate the Clinic Assistant on a fixed set of questions.

Run from the project root (database up, documents ingested):
    python -m evaluation.run_eval --label "baseline"          # full: retrieval + Claude + tool
    python -m evaluation.run_eval --retrieval-only --label x  # fast and free: retrieval only
"""
import argparse
import json
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from lingua import Language, LanguageDetectorBuilder

from app.config import CLAUDE_EFFORT, CLAUDE_MODEL, EMBEDDING_MODEL
from app.rag import answer_question
from app.retrieval import search

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVAL_DIR / "questions.json"
RESULTS_DIR = EVAL_DIR / "results"
K = 5

# Only these keys are pass/fail metrics; other fields (like "refused") are raw data.
METRIC_KEYS = (
    "hit_at_1", f"hit_at_{K}", "refusal_correct", "cited_expected", "language_match", "tool_correct",
)

LANGUAGE_CODES = {Language.ENGLISH: "en", Language.CROATIAN: "hr", Language.UKRAINIAN: "uk"}
_detector = LanguageDetectorBuilder.from_languages(*LANGUAGE_CODES).build()
_CITATION = re.compile(r"\[[^\]]+\.md\]")


def detect_language(text: str) -> str | None:
    """'en', 'hr', 'uk' or None. Citations are removed first so file names don't count."""
    return LANGUAGE_CODES.get(_detector.detect_language_of(_CITATION.sub("", text)))


def unique_in_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def retrieval_metrics(files: list[str], expected: list[str]) -> dict[str, bool]:
    return {
        "hit_at_1": bool(files) and files[0] in expected,
        f"hit_at_{K}": any(f in files for f in expected),
    }


def evaluate_retrieval_only(q: dict[str, Any]) -> dict[str, Any]:
    files = unique_in_order([c.source for c in search(q["question"], k=K)])
    return {"id": q["id"], "retrieved_files": files,
            **retrieval_metrics(files, q["expected_sources"])}


def evaluate_full(q: dict[str, Any]) -> dict[str, Any]:
    result = answer_question(q["question"], k=K)
    files = unique_in_order([c.source for c in result.retrieved])
    expected = q["expected_sources"]
    language = detect_language(result.answer)

    row: dict[str, Any] = {
        "id": q["id"],
        "type": q["type"],
        "question": q["question"],
        "answer": result.answer,
        "retrieved_files": files,
        "cited": result.sources,
        "refused": result.refused,
        "tool_calls": [asdict(t) for t in result.tool_calls],
        "answer_language": language,
        "refusal_correct": result.refused == (q["type"] == "unanswerable"),
        "language_match": language == q["language"],
    }
    if expected:
        row.update(retrieval_metrics(files, expected))
        row["cited_expected"] = set(expected) <= set(result.sources)
    if q["type"] == "availability":
        exp = q["expected_tool_input"]
        row["tool_correct"] = any(
            t.name == "check_availability"
            and t.input.get("date") == exp["date"]
            and t.input.get("procedure") == exp["procedure"]
            for t in result.tool_calls
        )
    return row


def failed_metrics(row: dict[str, Any]) -> list[str]:
    if "error" in row:
        return ["error"]
    return [key for key in METRIC_KEYS if row.get(key) is False]


def count(rows: list[dict[str, Any]], key: str) -> tuple[int, int]:
    """(how many True, how many rows have this metric)."""
    values = [r[key] for r in rows if key in r]
    return sum(values), len(values)


def fmt(passed: int, total: int) -> str:
    return f"{passed}/{total} ({passed / total:.0%})" if total else "n/a"


def summarize(rows: list[dict[str, Any]], retrieval_only: bool) -> dict[str, str]:
    summary = {
        "Retrieval hit@1": fmt(*count(rows, "hit_at_1")),
        f"Retrieval hit@{K}": fmt(*count(rows, f"hit_at_{K}")),
    }
    if retrieval_only:
        return summary
    unanswerable = [r for r in rows if r.get("type") == "unanswerable" and "error" not in r]
    answerable = [r for r in rows if r.get("type") not in (None, "unanswerable") and "error" not in r]
    summary.update({
        "Refusal accuracy (all)": fmt(*count(rows, "refusal_correct")),
        "  correct refusals (unanswerable)": fmt(sum(r["refused"] for r in unanswerable), len(unanswerable)),
        "  false refusals (answerable)": fmt(sum(r["refused"] for r in answerable), len(answerable)),
        "Cited correct file": fmt(*count(rows, "cited_expected")),
        "Language match": fmt(*count(rows, "language_match")),
        "Tool called correctly": fmt(*count(rows, "tool_correct")),
        "Errors": str(sum("error" in r for r in rows)),
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evaluation set")
    parser.add_argument("--retrieval-only", action="store_true", help="skip Claude (free, fast)")
    parser.add_argument("--label", default="", help="short name for this run, e.g. 'fixed-80'")
    args = parser.parse_args()

    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    if args.retrieval_only:
        questions = [q for q in questions if q["expected_sources"]]

    rows = []
    for q in questions:
        try:
            row = evaluate_retrieval_only(q) if args.retrieval_only else evaluate_full(q)
        except Exception as exc:  # one failing question must not stop the whole run
            row = {"id": q["id"], "type": q["type"], "error": repr(exc)}
        rows.append(row)
        failed = failed_metrics(row)
        print(f"{row['id']}: {'OK' if not failed else 'FAIL ' + ', '.join(failed)}")

    summary = summarize(rows, args.retrieval_only)
    print("\n| Metric | Result |\n|---|---|")
    for name, value in summary.items():
        print(f"| {name} | {value} |")

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS_DIR / f"{stamp}_{args.label or 'run'}.json".replace(" ", "_")
    out.write_text(json.dumps({
        "label": args.label,
        "timestamp": stamp,
        "config": {
            "embedding_model": EMBEDDING_MODEL,
            "claude_model": None if args.retrieval_only else CLAUDE_MODEL,
            "claude_effort": None if args.retrieval_only else CLAUDE_EFFORT,
            "k": K,
        },
        "summary": summary,
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {out.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
