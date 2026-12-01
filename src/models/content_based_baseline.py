"""
Content-based baseline (Week 1-2).

The user's profile is the rating-weighted (mean-centred) average of the fused
multimodal vectors of movies they rated; every catalogue item is scored by
brute-force cosine similarity to that profile. This is the baseline the
hybrid model is compared against, and its exhaustive scan is the
"brute-force" side of the latency benchmark.
"""

from __future__ import annotations

import numpy as np

from src.config import FINAL_TOP_K


def content_scores(profile_vec: np.ndarray, content: np.ndarray) -> np.ndarray:
    return np.asarray(content) @ profile_vec


def recommend(profile_vec: np.ndarray, content: np.ndarray, exclude: np.ndarray, k: int = FINAL_TOP_K) -> np.ndarray:
    scores = content_scores(profile_vec, content)
    scores[np.asarray(exclude, dtype=np.int64)] = -np.inf
    k = min(k, len(scores) - 1)
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


def recommend_popular(item_count: np.ndarray, exclude: np.ndarray, k: int = FINAL_TOP_K) -> np.ndarray:
    scores = np.asarray(item_count, dtype=np.float64).copy()
    scores[np.asarray(exclude, dtype=np.int64)] = -np.inf
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]
