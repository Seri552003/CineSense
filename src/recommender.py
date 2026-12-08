"""
Hybrid recommendation pipeline used by BOTH offline evaluation and the API.

    user profile -> two-tower user vector
        -> FAISS HNSW top-200 candidates (seen items filtered)
        -> per-candidate features (two-tower, LightGCN, multimodal content,
           genre affinity, popularity, quality, retrieval rank, cold flag)
        -> neural ranker (LightGCN-aware re-ranking) -> top-k

Inference is pure numpy + FAISS (no torch), so the serving image stays small
and big arrays are memory-mapped and shared between uvicorn workers.

``python -m src.recommender --export`` writes the serving artifacts
(item table, histories, item statistics) that the API loads.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (COLD_START_THRESHOLD, EMBEDDING_DIR, FAISS_TOP_K, FINAL_TOP_K, POSITIVE_RATING, SERVING_DIR,
                        SERVING_MMAP, TMDB_IMAGE_BASE_URL)
from src.data.loaders import item_statistics, load_dataset
from src.utils import UserHistory, get_logger, l2_normalize

logger = get_logger(__name__)

FEATURE_NAMES = ["tt_score", "gcn_score", "content_sim", "genre_affinity", "log_pop", "item_mean",
                 "log_rank", "is_cold", "log_hist_len"]


# ---------------------------------------------------------------------------
# Neural ranker (numpy forward pass; trained in src/models/ranker.py)
# ---------------------------------------------------------------------------
@dataclass
class Ranker:
    layers: list[tuple[np.ndarray, np.ndarray]]
    mean: np.ndarray
    std: np.ndarray
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = (x - self.mean) / self.std
        for j, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if j < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h.ravel()

    def save(self, path: Path) -> None:
        arrays = {"mean": self.mean, "std": self.std, "feature_names": np.array(self.feature_names)}
        for j, (w, b) in enumerate(self.layers):
            arrays[f"W{j}"], arrays[f"b{j}"] = w, b
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "Ranker":
        z = np.load(path, allow_pickle=False)
        n = sum(1 for k in z.files if k.startswith("W"))
        return cls([(z[f"W{j}"], z[f"b{j}"]) for j in range(n)], z["mean"], z["std"], list(z["feature_names"]))


@dataclass
class UserProfile:
    uidx: int | None
    hist_items: np.ndarray
    hist_ratings: np.ndarray
    tt_vec: np.ndarray | None
    gcn_vec: np.ndarray
    content_vec: np.ndarray
    genre_vec: np.ndarray

    @property
    def liked(self) -> np.ndarray:
        return self.hist_items[self.hist_ratings >= POSITIVE_RATING]


@dataclass
class Recommendation:
    iidx: int
    score: float
    signals: dict


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


class HybridRecommender:
    def __init__(self, items: pd.DataFrame, user_map: pd.DataFrame, item_tt, user_tt, item_gcn, user_gcn,
                 content, genres, item_count, item_mean, history: UserHistory, index, ranker: Ranker | None = None):
        self.items = items.reset_index(drop=True)
        self.item_tt, self.user_tt = item_tt, user_tt
        self.item_gcn, self.user_gcn = item_gcn, user_gcn
        self.content, self.genres = content, genres
        self.item_count, self.item_mean = item_count, item_mean
        self.history, self.index, self.ranker = history, index, ranker
        self.n_items = len(self.items)
        self.user_index = dict(zip(user_map["userId"].astype(int), user_map["uidx"].astype(int)))
        self.movie_index = dict(zip(self.items["movieId"].astype(int), self.items["iidx"].astype(int)))
        self.popular_order = np.argsort(-np.asarray(item_count))
        self._meta = self._build_meta()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, serving_dir: Path = SERVING_DIR, index_path: Path | None = None, variant: str = "full",
             mmap: bool = SERVING_MMAP) -> "HybridRecommender":
        from src.retrieval.faiss_index import INDEX_PATH, load_index

        mode = "r" if mmap else None
        arr = lambda name, d=serving_dir: np.load(d / f"{name}.npy", mmap_mode=mode)  # noqa: E731
        if variant == "fit":  # train-only histories: used to build ranker training data without leakage
            user_tt, history = arr("user_tt_fit", EMBEDDING_DIR), UserHistory.load(serving_dir, "history_fit", mmap)
        else:
            user_tt, history = arr("user_tt"), UserHistory.load(serving_dir, "history", mmap)
        ranker_path = serving_dir / "ranker.npz"
        ranker = Ranker.load(ranker_path) if (variant == "full" and ranker_path.exists()) else None
        return cls(
            items=pd.read_parquet(serving_dir / "items.parquet"),
            user_map=pd.read_parquet(serving_dir / "user_map.parquet"),
            item_tt=arr("item_tt"), user_tt=user_tt, item_gcn=arr("item_gcn"), user_gcn=arr("user_gcn"),
            content=arr("content"), genres=arr("genres"), item_count=arr("item_count"), item_mean=arr("item_mean"),
            history=history, index=load_index(index_path or INDEX_PATH), ranker=ranker,
        )

    def _build_meta(self) -> dict[str, np.ndarray]:
        """Column views over ``items`` (no copies); ``movie`` builds each dict on demand, so we don't keep a
        second Python object per movie for all 62K titles in every worker."""
        cols = ("movieId", "title", "year", "genres", "director", "cast", "overview", "poster_path")
        return {c: self.items[c].to_numpy() for c in cols}

    def movie(self, iidx: int) -> dict:
        m = self._meta
        poster, year = m["poster_path"][iidx], m["year"][iidx]
        poster = poster if isinstance(poster, str) and poster else None
        return {
            "movie_id": int(m["movieId"][iidx]), "title": str(m["title"][iidx]),
            "year": int(year) if pd.notna(year) else None,
            "genres": [str(g) for g in m["genres"][iidx]], "director": m["director"][iidx] or None,
            "cast": [str(c) for c in list(m["cast"][iidx])[:5]], "overview": m["overview"][iidx] or "",
            "poster_url": TMDB_IMAGE_BASE_URL + poster if poster else None,
        }

    def search_movies(self, query: str, limit: int = 10) -> list[dict]:
        q = query.lower().strip()
        if not q:
            return []
        titles = self.items["title"].str.lower()
        hits = self.items[titles.str.contains(q, regex=False)]
        hits = hits.assign(_pop=np.asarray(self.item_count)[hits["iidx"].to_numpy()]).nlargest(limit, "_pop")
        return [self.movie(int(i)) for i in hits["iidx"]]

    # ---------------------------------------------------------------- profiles
    def lookup_user(self, user_id: int) -> int | None:
        return self.user_index.get(int(user_id))

    def profile(self, uidx: int | None = None, seed_items: list[int] | None = None) -> UserProfile:
        if uidx is not None:
            items = np.asarray(self.history.items(uidx), dtype=np.int64)
            ratings = np.asarray(self.history.user_ratings(uidx), dtype=np.float32)
        else:
            items, ratings = np.zeros(0, np.int64), np.zeros(0, np.float32)
        seeds = np.zeros(0, np.int64)
        if seed_items:
            seeds = np.asarray([i for i in seed_items if i not in set(items.tolist())], dtype=np.int64)
            items = np.concatenate([items, seeds])
            ratings = np.concatenate([ratings, np.full(len(seeds), 5.0, np.float32)])

        liked = items[ratings >= POSITIVE_RATING] if len(items) else items
        if not len(liked) and len(items):
            liked = items[ratings >= ratings.mean()]

        if uidx is not None:
            tt_vec, gcn_vec = np.asarray(self.user_tt[uidx]), np.asarray(self.user_gcn[uidx])
            if len(seeds):
                tt_vec = l2_normalize(tt_vec + np.asarray(self.item_tt[seeds]).mean(0))
        elif len(liked):
            tt_vec = l2_normalize(np.asarray(self.item_tt[liked]).mean(0))
            gcn_vec = np.asarray(self.item_gcn[liked]).mean(0)
        else:
            tt_vec, gcn_vec = None, np.zeros(self.item_gcn.shape[1], np.float32)

        if len(items):
            w = ratings - ratings.mean()
            if np.abs(w).sum() < 1e-6:
                w = np.ones_like(ratings)
            content_vec = l2_normalize(w @ np.asarray(self.content[items]))
        else:
            content_vec = np.zeros(self.content.shape[1], np.float32)
        genre_vec = np.asarray(self.genres[liked]).sum(0) if len(liked) else np.zeros(self.genres.shape[1], np.float32)
        genre_vec = genre_vec / max(genre_vec.sum(), 1.0)
        return UserProfile(uidx, items, ratings, tt_vec, gcn_vec.astype(np.float32), content_vec, genre_vec)

    # ---------------------------------------------------------------- stages
    def retrieve(self, profile: UserProfile, n: int = FAISS_TOP_K) -> tuple[np.ndarray, np.ndarray]:
        from src.retrieval.faiss_index import search

        if profile.tt_vec is None:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        scores, ids = search(self.index, profile.tt_vec[None, :], n, exclude=profile.hist_items)
        keep = ids[0] >= 0
        return ids[0][keep].astype(np.int64), scores[0][keep].astype(np.float32)

    def features(self, profile: UserProfile, cand: np.ndarray, tt_scores: np.ndarray) -> np.ndarray:
        count = np.asarray(self.item_count)[cand]
        g = np.asarray(self.genres[cand])
        return np.column_stack([
            tt_scores,
            np.asarray(self.item_gcn[cand]) @ profile.gcn_vec,
            np.asarray(self.content[cand]) @ profile.content_vec,
            (g @ profile.genre_vec) / np.maximum(g.sum(1), 1.0),
            np.log1p(count),
            np.asarray(self.item_mean)[cand],
            np.log1p(np.arange(len(cand))),
            (count < COLD_START_THRESHOLD).astype(np.float32),
            np.full(len(cand), np.log1p(len(profile.hist_items)), np.float32),
        ]).astype(np.float32)

    def score(self, x: np.ndarray, mode: str = "hybrid") -> np.ndarray:
        if mode == "two_tower":
            return x[:, 0]
        if mode == "tt_gcn" or self.ranker is None:
            return _zscore(x[:, 0]) + _zscore(x[:, 1])
        return self.ranker(x)

    def rank(self, profile: UserProfile, cand: np.ndarray, tt_scores: np.ndarray, k: int = FINAL_TOP_K,
             mode: str = "hybrid") -> list[Recommendation]:
        if not len(cand):
            return self.popular(k, exclude=set(profile.hist_items.tolist()))
        x = self.features(profile, cand, tt_scores)
        s = self.score(x, mode)
        order = np.argsort(-s)[:k]
        return [Recommendation(int(cand[j]), float(s[j]), dict(zip(FEATURE_NAMES, x[j].tolist()))) for j in order]

    def popular(self, k: int = FINAL_TOP_K, exclude: set | None = None) -> list[Recommendation]:
        exclude = exclude or set()
        out = []
        for i in self.popular_order:
            if int(i) not in exclude:
                out.append(Recommendation(int(i), float(self.item_count[i]), {"popularity": float(self.item_count[i])}))
                if len(out) == k:
                    break
        return out

    def recommend(self, uidx: int | None = None, seed_items: list[int] | None = None, k: int = FINAL_TOP_K,
                  mode: str = "hybrid", n_candidates: int = FAISS_TOP_K) -> tuple[list[Recommendation], UserProfile]:
        profile = self.profile(uidx, seed_items)
        cand, tt_scores = self.retrieve(profile, max(n_candidates, k))
        return self.rank(profile, cand, tt_scores, k, mode), profile


# ---------------------------------------------------------------------------
# Serving artifact export
# ---------------------------------------------------------------------------
def export_serving_artifacts(out_dir: Path = SERVING_DIR) -> None:
    ds = load_dataset(with_test=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["iidx", "movieId", "title", "clean_title", "year", "genres", "director", "cast", "overview", "poster_path"]
    ds.items[cols].to_parquet(out_dir / "items.parquet", index=False)
    ds.user_map.to_parquet(out_dir / "user_map.parquet", index=False)
    UserHistory.from_frame(ds.train_val, ds.n_users).save(out_dir, "history")
    UserHistory.from_frame(ds.train, ds.n_users).save(out_dir, "history_fit")
    count, mean = item_statistics(ds.train, ds.n_items)
    np.save(out_dir / "item_count.npy", count)
    np.save(out_dir / "item_mean.npy", mean)
    for name in ("content", "genres"):
        shutil.copy(EMBEDDING_DIR / f"{name}.npy", out_dir / f"{name}.npy")
    logger.info("Exported serving artifacts -> %s", out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    if p.parse_args().export:
        export_serving_artifacts()
