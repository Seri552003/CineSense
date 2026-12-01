"""
Retrieval latency benchmark: brute-force cosine vs. FAISS HNSW (Week 5).

Both paths answer the same question - "top-k items for this user vector,
excluding items they've already seen" - one query at a time, single thread,
the way the API serves a request:

* brute_force : score every item (exact cosine), mask seen, argpartition + sort
* hnsw        : FAISS HNSW search, filter seen

Also sweeps ``efSearch`` and reports ANN recall@10 against exact search so the
latency/recall trade-off is explicit. Writes ``artifacts/reports/latency.json``.

Usage:
    python -m src.evaluation.benchmark_latency [--queries 2000]
"""

from __future__ import annotations

import argparse
import time

import faiss
import numpy as np

from src.config import FAISS_TOP_K, HNSW_EF_SEARCH, RANDOM_SEED, REPORTS_DIR, SERVING_DIR
from src.evaluation.metrics import latency_summary
from src.retrieval.faiss_index import INDEX_PATH, ann_recall, load_index, search
from src.utils import UserHistory, get_logger, save_json

logger = get_logger(__name__)


def brute_force_topk(user_vec: np.ndarray, items: np.ndarray, seen: np.ndarray, k: int) -> np.ndarray:
    scores = items @ user_vec
    scores[seen] = -np.inf
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


def hnsw_topk(index, user_vec: np.ndarray, seen: np.ndarray, k: int, ef: int) -> np.ndarray:
    _, ids = search(index, user_vec, k, exclude=seen, ef_search=ef)
    return ids[0][ids[0] >= 0]


def run(n_queries: int = 2000, k: int = FAISS_TOP_K, ef_values=(64, 128, 256, 512), seed: int = RANDOM_SEED) -> dict:
    faiss.omp_set_num_threads(1)
    items = np.ascontiguousarray(np.load(SERVING_DIR / "item_tt.npy"))
    users = np.load(SERVING_DIR / "user_tt.npy")
    history = UserHistory.load(SERVING_DIR, "history", mmap=False)
    index = load_index(INDEX_PATH)
    rng = np.random.default_rng(seed)
    q_idx = rng.choice(len(users), size=min(n_queries, len(users)), replace=False)
    queries = [(np.ascontiguousarray(users[u]), np.asarray(history.items(u), dtype=np.int64)) for u in q_idx]
    k = min(k, len(items) - 1)

    def time_it(fn) -> tuple[list[float], list[np.ndarray]]:
        for q, s in queries[:50]:  # warm-up
            fn(q, s)
        lat, out = [], []
        for q, s in queries:
            t0 = time.perf_counter()
            out.append(fn(q, s))
            lat.append((time.perf_counter() - t0) * 1000)
        return lat, out

    bf_lat, bf_out = time_it(lambda q, s: brute_force_topk(q, items, s, k))
    report = {"n_items": int(len(items)), "dim": int(items.shape[1]), "k": k, "n_queries": len(queries),
              "brute_force": latency_summary(bf_lat), "hnsw_sweep": {}}

    chosen_ef = max(HNSW_EF_SEARCH, k)  # FAISS needs efSearch >= k
    for ef in sorted({max(e, k) for e in ef_values} | {chosen_ef}):
        lat, out = time_it(lambda q, s, ef=ef: hnsw_topk(index, q, s, k, ef))
        report["hnsw_sweep"][ef] = {**latency_summary(lat), "recall@10": ann_recall(out, bf_out, 10),
                                    f"recall@{k}": ann_recall(out, bf_out, k)}

    chosen = report["hnsw_sweep"][chosen_ef]
    report["hnsw"] = {"efSearch": chosen_ef, **chosen}
    report["p95_latency_reduction"] = 1 - chosen["p95_ms"] / report["brute_force"]["p95_ms"]
    return report


def main(n_queries: int = 2000) -> dict:
    report = run(n_queries)
    save_json(report, REPORTS_DIR / "latency.json")
    bf, h = report["brute_force"], report["hnsw"]
    logger.info("brute-force p95=%.3fms | HNSW(ef=%d) p95=%.3fms recall@10=%.4f | p95 reduction=%.1f%%",
                bf["p95_ms"], h["efSearch"], h["p95_ms"], h["recall@10"], 100 * report["p95_latency_reduction"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--queries", type=int, default=2000)
    main(p.parse_args().queries)
