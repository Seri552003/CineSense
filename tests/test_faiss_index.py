"""Tests for src/retrieval/faiss_index.py."""

import numpy as np

from src.retrieval.faiss_index import ann_recall, build_exact, build_hnsw, load_index, save_index, search


def _data(n=5000, d=64, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(50, d))
    x = centers[rng.integers(0, 50, n)] + 0.5 * rng.normal(size=(n, d))
    return x.astype(np.float32), rng.normal(size=(200, d)).astype(np.float32)


def test_hnsw_recall_vs_exact():
    items, queries = _data()
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    _, ann = search(build_hnsw(items, ef_search=128), q, 10)
    _, exact = build_exact(items).search(q, 10)
    assert ann_recall(ann, exact, 10) >= 0.95


def test_save_load_roundtrip(tmp_path):
    items, queries = _data(n=1000)
    index = build_hnsw(items)
    path = tmp_path / "idx.index"
    save_index(index, path)
    loaded = load_index(path)  # same efSearch as the in-memory index
    _, a = search(index, queries[:5], 5)
    _, b = search(loaded, queries[:5], 5)
    np.testing.assert_array_equal(a, b)
