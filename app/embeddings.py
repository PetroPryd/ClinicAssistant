"""Turns text into vectors with a sentence-transformers model."""
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL

# E5 models were trained with these prefixes; other models (e.g. bge-m3) don't use them.
_USES_E5_PREFIXES = "e5" in EMBEDDING_MODEL.lower()


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the model once (first call downloads it, later calls reuse it)."""
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_passages(texts: list[str]) -> np.ndarray:
    """Embed document chunks. Returns shape (len(texts), dim), each row length 1."""
    if _USES_E5_PREFIXES:
        texts = [f"passage: {t}" for t in texts]
    return get_model().encode(
        texts, normalize_embeddings=True, batch_size=16, show_progress_bar=True
    )


def embed_query(text: str) -> np.ndarray:
    """Embed a user question. Returns shape (dim,)."""
    if _USES_E5_PREFIXES:
        text = f"query: {text}"
    return get_model().encode(text, normalize_embeddings=True)
