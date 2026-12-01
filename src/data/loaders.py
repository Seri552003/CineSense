"""Load the model-ready tables written by ``src.data.split``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR


@dataclass
class Dataset:
    items: pd.DataFrame
    user_map: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @property
    def n_users(self) -> int:
        return len(self.user_map)

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def train_val(self) -> pd.DataFrame:
        return pd.concat([self.train, self.val], ignore_index=True)


def load_dataset(with_test: bool = True) -> Dataset:
    read = lambda name: pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")  # noqa: E731
    return Dataset(
        items=read("items"),
        user_map=read("user_map"),
        train=read("train"),
        val=read("val"),
        test=read("test") if with_test else pd.DataFrame(columns=["uidx", "iidx", "rating", "timestamp"]),
    )


def item_statistics(train: pd.DataFrame, n_items: int, prior_weight: float = 10.0):
    """Train-set popularity, raw count and Bayesian-smoothed mean rating per item."""
    iidx = train["iidx"].to_numpy()
    r = train["rating"].to_numpy(np.float64)
    count = np.bincount(iidx, minlength=n_items).astype(np.float32)
    total = np.bincount(iidx, weights=r, minlength=n_items)
    mu = r.mean() if len(r) else 3.5
    mean = ((total + prior_weight * mu) / (count + prior_weight)).astype(np.float32)
    return count, mean
