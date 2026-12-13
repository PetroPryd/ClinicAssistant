import pytest

from app.chunking import chunk_by_heading, chunk_fixed

SAMPLE = """# Clinic – Topic

> Intro note.

## First section
Alpha text.

## Empty section

## Second section
Beta text.
"""


def test_heading_chunks_one_per_non_empty_section():
    chunks = chunk_by_heading("doc.md", SAMPLE)
    assert [c.heading for c in chunks] == ["Introduction", "First section", "Second section"]


def test_heading_chunk_keeps_title_heading_and_source():
    first = chunk_by_heading("doc.md", SAMPLE)[1]
    assert first.source == "doc.md"
    assert first.text == "Clinic – Topic\n## First section\nAlpha text."


def test_fixed_chunks_overlap_and_cover_all_words():
    markdown = "# Title\n" + " ".join(f"w{i}" for i in range(1, 11))  # w1 ... w10
    chunks = chunk_fixed("doc.md", markdown, size=4, overlap=1)
    words = [c.text.split("\n")[1].split() for c in chunks]
    assert words == [["w1", "w2", "w3", "w4"], ["w4", "w5", "w6", "w7"], ["w7", "w8", "w9", "w10"]]
    assert all(c.text.startswith("Title\n") for c in chunks)


def test_fixed_chunks_reject_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_fixed("doc.md", "# T\nsome words", size=5, overlap=5)
