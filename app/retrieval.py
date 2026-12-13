import sys
from dataclasses import dataclass

from app.db import get_connection
from app.embeddings import embed_query


@dataclass
class RetrievedChunk:
    source: str
    heading: str
    content: str
    distance: float


def search(question: str, k: int = 5) -> list[RetrievedChunk]:
    query_vector = embed_query(question)
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT source, heading, content, embedding <=> %(q)s AS distance
            FROM chunks
            ORDER BY embedding <=> %(q)s
            LIMIT %(k)s
            """,
            {"q": query_vector, "k": k},
        ).fetchall()
    return [RetrievedChunk(*row) for row in rows]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python -m app.retrieval "your question"')
    question = " ".join(sys.argv[1:])

    print(f"Q: {question}\n")
    for rank, chunk in enumerate(search(question), start=1):
        print(f"{rank}. {chunk.distance:.4f}  {chunk.source}  >  {chunk.heading}")


if __name__ == "__main__":
    main()
