"""Read clinic_docs/, split into chunks, embed them and rebuild the `chunks` table.

Run from the project root:
    python -m app.ingest
    python -m app.ingest --strategy fixed --size 80 --overlap 20
"""
import argparse

import numpy as np

from app.chunking import Chunk, chunk_by_heading, chunk_fixed
from app.config import DOCS_DIR, EMBEDDING_MODEL
from app.db import get_connection
from app.embeddings import embed_passages


def load_chunks(strategy: str, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        markdown = path.read_text(encoding="utf-8")
        if strategy == "heading":
            file_chunks = chunk_by_heading(path.name, markdown)
        else:
            file_chunks = chunk_fixed(path.name, markdown, size=size, overlap=overlap)
        print(f"  {path.name}: {len(file_chunks)} chunks")
        chunks.extend(file_chunks)
    return chunks


def rebuild_table(chunks: list[Chunk], embeddings: np.ndarray) -> None:
    dim = embeddings.shape[1]  # 768 for multilingual-e5-base; read from the data, not hard-coded
    with get_connection() as conn:  # leaving the block commits everything at once
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute(f"""
            CREATE TABLE chunks (
                id        SERIAL PRIMARY KEY,
                source    TEXT NOT NULL,
                heading   TEXT NOT NULL,
                content   TEXT NOT NULL,
                embedding vector({dim}) NOT NULL
            )
        """)
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (source, heading, content, embedding) VALUES (%s, %s, %s, %s)",
                [(c.source, c.heading, c.text, emb) for c, emb in zip(chunks, embeddings)],
            )
        conn.execute(
            "CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the vector index from clinic_docs/")
    parser.add_argument("--strategy", choices=["heading", "fixed"], default="heading")
    parser.add_argument("--size", type=int, default=80, help="words per chunk (fixed only)")
    parser.add_argument("--overlap", type=int, default=20, help="overlapping words (fixed only)")
    args = parser.parse_args()

    print(f"Chunking ({args.strategy}) files in {DOCS_DIR.name}/ ...")
    chunks = load_chunks(args.strategy, args.size, args.overlap)

    print(f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL} ...")
    embeddings = embed_passages([c.text for c in chunks])

    rebuild_table(chunks, embeddings)
    print(f"Done: {len(chunks)} chunks stored, vector size {embeddings.shape[1]}.")


if __name__ == "__main__":
    main()
