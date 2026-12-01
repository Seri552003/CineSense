"""
Build model-ready tables from the processed MovieLens + TMDB data.

* ``items.parquet``  - every movie (62K for ML-25M) with a contiguous ``iidx``,
  merged with TMDB overview / cast / director / poster.
* ``user_map.parquet`` - userId -> contiguous ``uidx``.
* ``train.parquet`` / ``val.parquet`` / ``test.parquet`` - chronological
  per-user split: the last 20% of each user's ratings are test; the last 10%
  of what remains is validation (ranker training + early stopping).

Logged API feedback (``data/processed/feedback.parquet``) is appended to the
ratings before splitting so each retraining cycle learns from it.

Usage:
    python -m src.data.split [--sample-users 20000]
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from src.config import EXTERNAL_DIR, PROCESSED_DIR, RANDOM_SEED, TEST_RATIO, VAL_RATIO
from src.utils import get_logger

logger = get_logger(__name__)

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def _as_list(x) -> list:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    return [str(v) for v in x]


def build_item_table(movies: pd.DataFrame, tmdb: pd.DataFrame | None) -> pd.DataFrame:
    items = movies.copy()
    items["genres"] = items["genres"].apply(lambda g: [x for x in _as_list(g) if x != "(no genres listed)"])
    items["year"] = items["title"].str.extract(_YEAR_RE, expand=False).astype("float").astype("Int64")
    items["clean_title"] = items["title"].str.replace(_YEAR_RE, "", regex=True).str.strip()

    if tmdb is not None and not tmdb.empty:
        tmdb = tmdb.drop_duplicates("tmdbId").rename(columns={"genres": "tmdb_genres"})
        tmdb["tmdbId"] = tmdb["tmdbId"].astype("Int64")
        items["tmdbId"] = items["tmdbId"].astype("Int64")
        items = items.merge(tmdb, on="tmdbId", how="left")
    for col in ("overview", "poster_path", "director"):
        if col not in items:
            items[col] = None
    items["cast"] = items["cast"].apply(_as_list) if "cast" in items else [[] for _ in range(len(items))]
    items["overview"] = items["overview"].fillna("").astype(str)
    items["director"] = items["director"].fillna("").astype(str)

    items = items.sort_values("movieId").reset_index(drop=True)
    items["iidx"] = np.arange(len(items), dtype=np.int32)
    cols = ["iidx", "movieId", "title", "clean_title", "year", "genres", "tmdbId",
            "overview", "director", "cast", "poster_path"]
    return items[cols]


def chronological_split(ratings: pd.DataFrame, test_ratio: float = TEST_RATIO,
                        val_ratio: float = VAL_RATIO) -> pd.DataFrame:
    """Label each rating train / val / test using per-user time order (no future leakage)."""
    ratings = ratings.sort_values(["userId", "timestamp", "movieId"], kind="stable").reset_index(drop=True)
    pos = ratings.groupby("userId").cumcount().to_numpy()
    n = ratings.groupby("userId")["movieId"].transform("size").to_numpy()

    n_test = np.maximum(1, np.floor(n * test_ratio)).astype(int)
    n_trainval = n - n_test
    n_val = np.where(n_trainval >= 3, np.maximum(1, np.floor(n_trainval * val_ratio)), 0).astype(int)

    split = np.full(len(ratings), "train", dtype=object)
    split[pos >= n - n_test - n_val] = "val"
    split[pos >= n - n_test] = "test"
    ratings["split"] = split
    return ratings


def load_feedback() -> pd.DataFrame | None:
    path = PROCESSED_DIR / "feedback.parquet"
    if not path.exists():
        return None
    fb = pd.read_parquet(path)
    fb = fb[fb["feedback"].isin(["like", "dislike"])]
    return pd.DataFrame({
        "userId": fb["user_id"].astype(int),
        "movieId": fb["movie_id"].astype(int),
        "rating": np.where(fb["feedback"] == "like", 5.0, 1.0),
        "timestamp": pd.to_datetime(fb["ts"], unit="s"),
    })


def main(sample_users: int | None = None, seed: int = RANDOM_SEED) -> None:
    ratings = pd.read_parquet(PROCESSED_DIR / "ratings_clean.parquet")
    movies = pd.read_parquet(PROCESSED_DIR / "movies_clean.parquet")
    tmdb_path = EXTERNAL_DIR / "tmdb_metadata.parquet"
    tmdb = pd.read_parquet(tmdb_path) if tmdb_path.exists() else None
    if tmdb is None:
        logger.warning("No TMDB cache at %s - items will have no overview/cast/poster", tmdb_path)

    feedback = load_feedback()
    if feedback is not None and len(feedback):
        logger.info("Appending %d logged feedback events to ratings", len(feedback))
        ratings = pd.concat([ratings, feedback], ignore_index=True)
        ratings = ratings.drop_duplicates(["userId", "movieId"], keep="last")

    if sample_users:
        rng = np.random.default_rng(seed)
        users = ratings["userId"].unique()
        keep = rng.choice(users, size=min(sample_users, len(users)), replace=False)
        ratings = ratings[ratings["userId"].isin(keep)]
        logger.info("Sampled %d users -> %d ratings", len(keep), len(ratings))

    items = build_item_table(movies, tmdb)
    ratings = ratings[ratings["movieId"].isin(items["movieId"])]
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"]).astype("int64") // 10**9

    user_ids = np.sort(ratings["userId"].unique())
    user_map = pd.DataFrame({"userId": user_ids, "uidx": np.arange(len(user_ids), dtype=np.int32)})

    ratings = chronological_split(ratings)
    ratings = ratings.merge(user_map, on="userId").merge(items[["movieId", "iidx"]], on="movieId")
    cols = ["uidx", "iidx", "userId", "movieId", "rating", "timestamp"]

    items.to_parquet(PROCESSED_DIR / "items.parquet", index=False)
    user_map.to_parquet(PROCESSED_DIR / "user_map.parquet", index=False)
    for name in ("train", "val", "test"):
        part = ratings.loc[ratings["split"] == name, cols].reset_index(drop=True)
        part.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
        logger.info("%-5s %10d ratings", name, len(part))
    logger.info("%d users, %d items (%d with >=1 rating)", len(user_map), len(items), ratings["iidx"].nunique())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample-users", type=int, default=None, help="Subsample users for quick experiments")
    a = p.parse_args()
    main(a.sample_users)
