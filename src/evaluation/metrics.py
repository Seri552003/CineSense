"""
Offline evaluation metrics (Week 7).

Ranking metrics use binary relevance: an item is relevant if it is in the
user's held-out test positives. ``ranked`` is the model's ordered list of item
indices and ``relevant`` a set of item indices.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def dcg_at_k(ranked: Sequence[int], relevant: set, k: int) -> float:
    return float(sum(1.0 / np.log2(pos + 2) for pos, item in enumerate(ranked[:k]) if item in relevant))


def ndcg_at_k(ranked: Sequence[int], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    ideal = sum(1.0 / np.log2(pos + 2) for pos in range(min(len(relevant), k)))
    return dcg_at_k(ranked, relevant, k) / ideal


def recall_at_k(ranked: Sequence[int], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / min(len(relevant), k)


def precision_at_k(ranked: Sequence[int], relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k


def hit_rate_at_k(ranked: Sequence[int], relevant: set, k: int) -> float:
    return float(bool(set(ranked[:k]) & relevant))


def mrr_at_k(ranked: Sequence[int], relevant: set, k: int) -> float:
    for pos, item in enumerate(ranked[:k]):
        if item in relevant:
            return 1.0 / (pos + 1)
    return 0.0


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else float("nan")


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else float("nan")


def catalog_coverage(rec_lists: Iterable[Sequence[int]], n_items: int) -> float:
    seen = set()
    for recs in rec_lists:
        seen.update(recs)
    return len(seen) / n_items if n_items else 0.0


def intra_list_diversity(rec_lists: Iterable[Sequence[int]], item_emb: np.ndarray) -> float:
    """Mean (1 - cosine similarity) over all pairs inside each list, averaged over lists."""
    scores = []
    for recs in rec_lists:
        if len(recs) < 2:
            continue
        e = item_emb[np.asarray(recs)]
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        sim = e @ e.T
        n = len(recs)
        scores.append(1.0 - (sim.sum() - np.trace(sim)) / (n * (n - 1)))
    return float(np.mean(scores)) if scores else 0.0


def ranking_metrics(ranked: Sequence[int], relevant: set, ks=(5, 10, 20)) -> dict[str, float]:
    out = {}
    for k in ks:
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, relevant, k)
        out[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
        out[f"hit@{k}"] = hit_rate_at_k(ranked, relevant, k)
    out["mrr@10"] = mrr_at_k(ranked, relevant, 10)
    return out


def latency_summary(samples_ms: Sequence[float]) -> dict[str, float]:
    a = np.asarray(samples_ms, dtype=float)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max())}
