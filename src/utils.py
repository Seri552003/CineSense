"""Small shared helpers: logging, seeding, sparse user histories, JSON reports."""

from __future__ import annotations

import json
import logging
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    return logging.getLogger(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # serving image has no torch
        pass


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


@contextmanager
def timer(logger: logging.Logger, label: str):
    start = time.perf_counter()
    yield
    logger.info("%s took %.1fs", label, time.perf_counter() - start)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    with open(path) as f:
        return json.load(f)


@dataclass
class UserHistory:
    """CSR-style per-user interaction history, chronologically ordered."""

    indptr: np.ndarray
    indices: np.ndarray
    ratings: np.ndarray

    @classmethod
    def from_frame(cls, df, n_users: int) -> "UserHistory":
        sort_cols = ["uidx", "timestamp"] if "timestamp" in df.columns else ["uidx"]
        df = df.sort_values(sort_cols, kind="stable")
        counts = np.bincount(df["uidx"].to_numpy(), minlength=n_users)
        indptr = np.zeros(n_users + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        return cls(
            indptr=indptr,
            indices=df["iidx"].to_numpy(dtype=np.int32),
            ratings=df["rating"].to_numpy(dtype=np.float32),
        )

    @property
    def n_users(self) -> int:
        return len(self.indptr) - 1

    def items(self, u: int) -> np.ndarray:
        return self.indices[self.indptr[u]:self.indptr[u + 1]]

    def user_ratings(self, u: int) -> np.ndarray:
        return self.ratings[self.indptr[u]:self.indptr[u + 1]]

    def save(self, directory: Path, prefix: str = "history") -> None:
        np.save(directory / f"{prefix}_indptr.npy", self.indptr)
        np.save(directory / f"{prefix}_indices.npy", self.indices)
        np.save(directory / f"{prefix}_ratings.npy", self.ratings)

    @classmethod
    def load(cls, directory: Path, prefix: str = "history", mmap: bool = True) -> "UserHistory":
        mode = "r" if mmap else None
        return cls(
            indptr=np.load(directory / f"{prefix}_indptr.npy", mmap_mode=mode),
            indices=np.load(directory / f"{prefix}_indices.npy", mmap_mode=mode),
            ratings=np.load(directory / f"{prefix}_ratings.npy", mmap_mode=mode),
        )


def last_positive_history(history: UserHistory, n_items: int, length: int, threshold: float) -> np.ndarray:
    """Matrix (n_users x length) of each user's most recent positive items, padded with n_items."""
    out = np.full((history.n_users, length), n_items, dtype=np.int64)
    for u in range(history.n_users):
        items = history.items(u)
        pos = items[history.user_ratings(u) >= threshold]
        if len(pos):
            pos = pos[-length:]
            out[u, : len(pos)] = pos
    return out
