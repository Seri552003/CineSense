"""
Generate a small synthetic dataset in the exact MovieLens-25M + TMDB format.

It lets the whole pipeline (features -> models -> FAISS -> API) run offline,
in CI, and in the test-suite without downloading 250 MB. Preferences are driven
by latent genre factors, and overview text, directors and cast are tied to the
same genres, so content features carry real signal and cold-start can be tested.

Usage:
    CINESENSE_HOME=/tmp/cinesense_demo python -m src.data.synthetic --users 2000 --movies 3000
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import EXTERNAL_DIR, GENRES, MOVIELENS_DIR_NAME, RAW_DIR, RANDOM_SEED
from src.utils import get_logger

logger = get_logger(__name__)

_GENRE_WORDS = {
    "Action": "explosive chase mercenary heist showdown rescue",
    "Adventure": "quest expedition treasure jungle journey island",
    "Animation": "animated talking toys colorful magical friends",
    "Children": "kids family puppy school friendship lesson",
    "Comedy": "hilarious misadventure awkward wedding prank roommates",
    "Crime": "mob detective cartel corrupt heist gangster",
    "Documentary": "real footage interviews history investigation nature",
    "Drama": "family grief struggle relationship redemption loss",
    "Fantasy": "wizard dragon kingdom prophecy sorcery elves",
    "Film-Noir": "shadowy femme fatale private eye rain smoke",
    "Horror": "haunted demon slasher cursed possession nightmare",
    "IMAX": "spectacular large format immersive aerial vistas",
    "Musical": "songs dance stage broadway singer rhythm",
    "Mystery": "clue murder puzzle secret disappearance riddle",
    "Romance": "love affair heartbreak wedding passion soulmate",
    "Sci-Fi": "spaceship alien robot future galaxy dystopia",
    "Thriller": "conspiracy hostage killer suspense tense escape",
    "War": "soldiers battle frontline platoon invasion trenches",
    "Western": "outlaw sheriff frontier saloon cattle desert",
    "(no genres listed)": "story people life events time place",
}
_REAL_GENRES = [g for g in GENRES if g not in ("IMAX", "(no genres listed)")]


def generate(n_users: int = 2000, n_movies: int = 3000, latent_dim: int = 8, seed: int = RANDOM_SEED):
    rng = np.random.default_rng(seed)
    n_genres = len(_REAL_GENRES)
    genre_vecs = rng.normal(size=(n_genres, latent_dim))

    # ---- movies -----------------------------------------------------------
    movie_ids = np.arange(1, n_movies + 1)
    movie_genres, movie_vecs, years = [], [], []
    for _ in range(n_movies):
        k = rng.integers(1, 4)
        gs = rng.choice(n_genres, size=k, replace=False)
        movie_genres.append(gs)
        movie_vecs.append(genre_vecs[gs].mean(0) + 0.35 * rng.normal(size=latent_dim))
        years.append(int(rng.integers(1950, 2020)))
    movie_vecs = np.stack(movie_vecs)

    directors = {g: [f"Director {g[:3]}{j}" for j in range(6)] for g in _REAL_GENRES}
    actors = {g: [f"Actor {g[:3]}{j}" for j in range(15)] for g in _REAL_GENRES}

    movies, links, tmdb = [], [], []
    for idx, mid in enumerate(movie_ids):
        gnames = [_REAL_GENRES[g] for g in movie_genres[idx]]
        primary = gnames[0]
        words = " ".join(rng.choice(" ".join(_GENRE_WORDS[g] for g in gnames).split(), size=12))
        title = f"Synthetic {primary} Story {mid} ({years[idx]})"
        movies.append({"movieId": mid, "title": title, "genres": "|".join(gnames)})
        links.append({"movieId": mid, "imdbId": 1_000_000 + mid, "tmdbId": 500_000 + mid})
        cast_pool = sum((actors[g] for g in gnames), [])
        tmdb.append({
            "tmdbId": 500_000 + mid,
            "overview": f"A {primary.lower()} film about {words}.",
            "poster_path": None,
            "genres": gnames,
            "cast": list(rng.choice(cast_pool, size=min(5, len(cast_pool)), replace=False)),
            "director": str(rng.choice(directors[primary])),
            "release_date": f"{years[idx]}-06-01",
            "vote_average": float(np.round(rng.uniform(4, 9), 1)),
        })

    # ---- ratings ------------------------------------------------------------
    popularity = rng.zipf(1.6, size=n_movies).astype(float)
    popularity = np.minimum(popularity, np.quantile(popularity, 0.99))
    never_rated = rng.random(n_movies) < 0.08  # pure cold-start items (content only)
    popularity[never_rated] = 0.0

    user_vecs = genre_vecs[rng.integers(0, n_genres, size=n_users)] + 0.6 * rng.normal(size=(n_users, latent_dim))
    rows = []
    base_ts = 1_400_000_000
    for u in range(n_users):
        n_r = int(np.clip(rng.lognormal(3.3, 0.8), 6, 400))
        affinity = movie_vecs @ user_vecs[u] / np.sqrt(latent_dim)
        logits = np.log(popularity + 1e-9) + 1.5 * affinity
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        n_r = min(n_r, int((probs > 0).sum()))
        items = rng.choice(n_movies, size=n_r, replace=False, p=probs)
        z = (affinity[items] - affinity.mean()) / (affinity.std() + 1e-9)
        ratings = np.clip(np.round((3.2 + 0.9 * z + 0.5 * rng.normal(size=n_r)) * 2) / 2, 0.5, 5.0)
        ts = base_ts + np.sort(rng.integers(0, 150_000_000, size=n_r))
        for it, r, t in zip(items, ratings, ts):
            rows.append((u + 1, int(movie_ids[it]), float(r), int(t)))

    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    return ratings, pd.DataFrame(movies), pd.DataFrame(links), pd.DataFrame(tmdb)


def main(n_users: int = 2000, n_movies: int = 3000, seed: int = RANDOM_SEED) -> None:
    ratings, movies, links, tmdb = generate(n_users, n_movies, seed=seed)
    out = RAW_DIR / MOVIELENS_DIR_NAME
    out.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(out / "ratings.csv", index=False)
    movies.to_csv(out / "movies.csv", index=False)
    links.to_csv(out / "links.csv", index=False)
    tmdb.to_parquet(EXTERNAL_DIR / "tmdb_metadata.parquet", index=False)
    logger.info("Synthetic dataset: %d users, %d movies, %d ratings -> %s", n_users, n_movies, len(ratings), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--users", type=int, default=2000)
    p.add_argument("--movies", type=int, default=3000)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    a = p.parse_args()
    main(a.users, a.movies, a.seed)
