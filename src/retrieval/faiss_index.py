"""
Build and query the FAISS HNSW index over two-tower item embeddings (Week 5).

Embeddings are L2-normalised, so inner product == cosine similarity.
``HNSW32`` (M=32, efConstruction=200) gives sub-millisecond queries over the
62K-movie catalogue; ``efSearch`` trades recall for latency and is chosen
so ANN recall@10 against exact search stays >= 97% (see benchmark_latency).

Usage:
    python -m src.retrieval.faiss_index --build
"""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np

from src.config import HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH, HNSW_M, INDEX_DIR, RANDOM_SEED, REPORTS_DIR, SERVING_DIR
from src.utils import get_logger, l2_normalize, save_json

logger = get_logger(__name__)
INDEX_PATH = INDEX_DIR / "items_hnsw.index"


def build_hnsw(emb: np.ndarray, m: int = HNSW_M, ef_construction: int = HNSW_EF_CONSTRUCTION,
               ef_search: int = HNSW_EF_SEARCH) -> faiss.Index:
    emb = np.ascontiguousarray(l2_normalize(emb))
    index = faiss.IndexHNSWFlat(emb.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search
    index.add(emb)
    return index


def build_exact(emb: np.ndarray) -> faiss.Index:
    emb = np.ascontiguousarray(l2_normalize(emb))
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


def set_ef_search(index: faiss.Index, ef: int) -> None:
    faiss.downcast_index(index).hnsw.efSearch = ef


def save_index(index: faiss.Index, path: Path = INDEX_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: Path = INDEX_PATH, ef_search: int = HNSW_EF_SEARCH) -> faiss.Index:
    index = faiss.read_index(str(path))
    if isinstance(faiss.downcast_index(index), faiss.IndexHNSW):
        set_ef_search(index, ef_search)
    return index


def search(index: faiss.Index, queries: np.ndarray, k: int, exclude: np.ndarray | None = None,
           ef_search: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Top-k inner-product search. ``exclude`` ids (e.g. already-seen movies) are filtered
    *inside* the HNSW traversal via an IDSelector, so k never has to grow with history length."""
    q = np.ascontiguousarray(np.atleast_2d(queries).astype(np.float32))
    k = min(k, index.ntotal)
    hnsw = getattr(faiss.downcast_index(index), "hnsw", None)
    ef = max(ef_search or (hnsw.efSearch if hnsw is not None else 0), k)
    if exclude is None or not len(exclude):
        if hnsw is None:
            return index.search(q, k)
        return index.search(q, k, params=faiss.SearchParametersHNSW(efSearch=ef))
    batch = faiss.IDSelectorBatch(np.ascontiguousarray(exclude, dtype=np.int64))
    sel = faiss.IDSelectorNot(batch)
    params = faiss.SearchParametersHNSW(sel=sel, efSearch=ef) if hnsw is not None else faiss.SearchParameters(sel=sel)
    scores, ids = index.search(q, k, params=params)
    del batch  # selectors must outlive the search call
    return scores, ids


def ann_recall(ann_ids: np.ndarray, exact_ids: np.ndarray, k: int) -> float:
    hits = [len(set(a[:k]) & set(e[:k])) / k for a, e in zip(ann_ids, exact_ids)]
    return float(np.mean(hits))


def main(n_queries: int = 2000) -> faiss.Index:
    items = np.load(SERVING_DIR / "item_tt.npy")
    logger.info("Building HNSW (M=%d, efC=%d) over %d x %d item embeddings", HNSW_M, HNSW_EF_CONSTRUCTION, *items.shape)
    index = build_hnsw(items)
    save_index(index)

    users = np.load(SERVING_DIR / "user_tt.npy")
    rng = np.random.default_rng(RANDOM_SEED)
    q = users[rng.choice(len(users), size=min(n_queries, len(users)), replace=False)]
    _, ann = search(index, q, 10)
    _, exact = build_exact(items).search(np.ascontiguousarray(q), 10)
    recall = ann_recall(ann, exact, 10)
    save_json({"n_items": int(items.shape[0]), "dim": int(items.shape[1]), "M": HNSW_M,
               "efConstruction": HNSW_EF_CONSTRUCTION, "efSearch": HNSW_EF_SEARCH, "recall@10_vs_exact": recall},
              REPORTS_DIR / "faiss_index.json")
    logger.info("Saved index -> %s  (ANN recall@10 vs exact = %.4f)", INDEX_PATH, recall)
    return index


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true", help="Build the HNSW index from artifacts/serving/item_tt.npy")
    a = p.parse_args()
    if not a.build:
        p.error("nothing to do - pass --build")
    main()
