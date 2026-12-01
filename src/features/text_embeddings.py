"""
SBERT text embeddings for every movie (Week 3).

Each movie becomes one document - title, genres, TMDB plot overview, director
and top cast - encoded with ``all-MiniLM-L6-v2`` (384-d, L2-normalised).

``--backend tfidf`` (TF-IDF + truncated SVD to the same width) is an offline
fallback used by the tests and the synthetic smoke-test; ``auto`` uses SBERT
when it can be loaded and falls back with a loud warning otherwise.

Usage:
    python -m src.features.text_embeddings [--backend sbert|tfidf|auto]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import EMBEDDING_DIR, PROCESSED_DIR, SBERT_DIM, SBERT_MODEL_NAME
from src.utils import get_logger, l2_normalize, save_json

logger = get_logger(__name__)


def build_item_documents(items: pd.DataFrame) -> list[str]:
    docs = []
    for row in items.itertuples(index=False):
        parts = [str(row.clean_title)]
        if len(row.genres):
            parts.append("Genres: " + ", ".join(row.genres) + ".")
        if row.overview:
            parts.append(str(row.overview))
        if row.director:
            parts.append(f"Directed by {row.director}.")
        if len(row.cast):
            parts.append("Starring " + ", ".join(list(row.cast)[:5]) + ".")
        docs.append(" ".join(parts))
    return docs


def encode_sbert(texts: list[str], model_name: str = SBERT_MODEL_NAME, batch_size: int = 256) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True)
    return emb.astype(np.float32)


def encode_tfidf(texts: list[str], dim: int = SBERT_DIM, seed: int = 0) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    tfidf = TfidfVectorizer(max_features=50_000, sublinear_tf=True, ngram_range=(1, 2), min_df=1)
    x = tfidf.fit_transform(texts)
    n_comp = max(1, min(dim, x.shape[1] - 1, x.shape[0] - 1))
    z = TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(x)
    if n_comp < dim:  # keep a fixed width so downstream shapes never change
        z = np.pad(z, ((0, 0), (0, dim - n_comp)))
    return l2_normalize(z)


def encode(texts: list[str], backend: str = "auto") -> tuple[np.ndarray, str]:
    if backend in ("sbert", "auto"):
        try:
            return encode_sbert(texts), "sbert"
        except Exception as exc:  # noqa: BLE001 - offline / missing package
            if backend == "sbert":
                raise
            logger.warning("SBERT unavailable (%s) - FALLING BACK TO TF-IDF+SVD text features", exc)
    return encode_tfidf(texts), "tfidf"


def main(backend: str = "auto") -> np.ndarray:
    items = pd.read_parquet(PROCESSED_DIR / "items.parquet")
    docs = build_item_documents(items)
    logger.info("Encoding %d item documents (backend=%s)", len(docs), backend)
    emb, used = encode(docs, backend)
    np.save(EMBEDDING_DIR / "text.npy", emb)
    save_json({"backend": used, "dim": int(emb.shape[1]), "n_items": int(emb.shape[0])},
              EMBEDDING_DIR / "text_meta.json")
    logger.info("Saved text embeddings %s (%s) -> %s", emb.shape, used, EMBEDDING_DIR / "text.npy")
    return emb


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["auto", "sbert", "tfidf"], default="auto")
    main(p.parse_args().backend)
