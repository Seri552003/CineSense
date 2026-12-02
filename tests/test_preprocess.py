"""Tests for src/data/preprocess.py and src/data/split.py."""

import numpy as np
import pandas as pd

from src.data.preprocess import filter_sparse_users_items
from src.data.split import build_item_table, chronological_split


def _ratings(n_users=20, per_user=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        for j in range(per_user):
            rows.append((u, int(rng.integers(0, 50)), float(rng.integers(1, 6)), 1_000 + 10 * j + u))
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def test_filter_sparse_users_items():
    df = pd.DataFrame({"userId": [1] * 5 + [2], "movieId": [10, 10, 10, 10, 10, 11], "rating": 4.0})
    out = filter_sparse_users_items(df, min_user_ratings=2, min_item_ratings=2)
    assert set(out["userId"]) == {1} and set(out["movieId"]) == {10}


def test_chronological_split_has_no_future_leakage():
    df = chronological_split(_ratings())
    for _, g in df.groupby("userId"):
        train_ts = g.loc[g["split"] != "test", "timestamp"]
        test_ts = g.loc[g["split"] == "test", "timestamp"]
        assert len(test_ts) >= 1
        assert train_ts.max() <= test_ts.min()
        val_ts = g.loc[g["split"] == "val", "timestamp"]
        if len(val_ts):
            assert g.loc[g["split"] == "train", "timestamp"].max() <= val_ts.min()
    frac_test = (df["split"] == "test").mean()
    assert 0.15 <= frac_test <= 0.25


def test_build_item_table_merges_tmdb_and_parses_year():
    movies = pd.DataFrame({"movieId": [2, 1], "title": ["B (1999)", "A (2001)"],
                           "genres": [["Drama"], ["(no genres listed)"]], "imdbId": [1, 2], "tmdbId": [20, 10]})
    tmdb = pd.DataFrame({"tmdbId": [10], "overview": ["plot"], "poster_path": ["/a.jpg"], "genres": [["X"]],
                         "cast": [["Ann", "Bob"]], "director": ["Dee"], "release_date": ["2001-01-01"],
                         "vote_average": [7.0]})
    items = build_item_table(movies, tmdb)
    assert items["movieId"].tolist() == [1, 2] and items["iidx"].tolist() == [0, 1]
    assert items.loc[0, "year"] == 2001 and items.loc[0, "clean_title"] == "A"
    assert items.loc[0, "director"] == "Dee" and list(items.loc[0, "cast"]) == ["Ann", "Bob"]
    assert list(items.loc[0, "genres"]) == []          # "(no genres listed)" dropped
    assert items.loc[1, "overview"] == "" and items.loc[1, "director"] == ""
