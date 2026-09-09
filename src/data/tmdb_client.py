"""
TMDB API client (Week 1).

Fetches poster paths, plot overviews, and cast/director metadata for
each MovieLens movie via its linked tmdbId, and caches the results to
data/external/tmdb_metadata.parquet so later runs don't re-fetch everything.
"""

import logging
import time

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm

from src.config import EXTERNAL_DIR, PROCESSED_DIR, TMDB_API_BASE_URL, TMDB_API_KEY

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CACHE_PATH = EXTERNAL_DIR / "tmdb_metadata.parquet"
REQUEST_DELAY_SECONDS = 0.05  # well under TMDB's rate limit


def _build_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def fetch_movie_metadata(session: requests.Session, tmdb_id: int):
    """Fetch overview, poster path, genres, top cast, and director for one movie."""
    if not TMDB_API_KEY:
        raise RuntimeError("TMDB_API_KEY is not set. Add it to your .env file.")

    url = f"{TMDB_API_BASE_URL}/movie/{tmdb_id}"
    params = {"api_key": TMDB_API_KEY, "append_to_response": "credits"}

    response = session.get(url, params=params, timeout=10)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    data = response.json()

    cast = [c["name"] for c in data.get("credits", {}).get("cast", [])[:5]]
    crew = data.get("credits", {}).get("crew", [])
    director = next((c["name"] for c in crew if c.get("job") == "Director"), None)

    return {
        "tmdbId": tmdb_id,
        "overview": data.get("overview", ""),
        "poster_path": data.get("poster_path"),
        "genres": [g["name"] for g in data.get("genres", [])],
        "cast": cast,
        "director": director,
        "release_date": data.get("release_date"),
        "vote_average": data.get("vote_average"),
    }


def load_cache() -> pd.DataFrame:
    if CACHE_PATH.exists():
        return pd.read_parquet(CACHE_PATH)
    return pd.DataFrame(columns=["tmdbId"])


def fetch_all(limit=None) -> pd.DataFrame:
    """Fetch TMDB metadata for every movie in movies_clean.parquet, skipping
    any tmdbId already cached from a previous run."""
    movies = pd.read_parquet(PROCESSED_DIR / "movies_clean.parquet")
    movies = movies.dropna(subset=["tmdbId"])
    movies["tmdbId"] = movies["tmdbId"].astype(int)

    cache = load_cache()
    already_fetched = set(cache["tmdbId"]) if not cache.empty else set()

    todo = movies[~movies["tmdbId"].isin(already_fetched)]
    if limit is not None:
        todo = todo.head(limit)

    logger.info("Fetching TMDB metadata for %d movies (%d already cached)", len(todo), len(already_fetched))

    session = _build_session()
    results = []
    for tmdb_id in tqdm(todo["tmdbId"].tolist(), desc="TMDB fetch"):
        try:
            record = fetch_movie_metadata(session, tmdb_id)
        except requests.RequestException as exc:
            logger.warning("Failed to fetch tmdbId=%s: %s", tmdb_id, exc)
            continue
        if record is not None:
            results.append(record)
        time.sleep(REQUEST_DELAY_SECONDS)

    new_df = pd.DataFrame(results)
    combined = pd.concat([cache, new_df], ignore_index=True) if not cache.empty else new_df

    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(CACHE_PATH, index=False)
    logger.info("Saved %d TMDB records -> %s", len(combined), CACHE_PATH)
    return combined


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only fetch this many movies (for testing)")
    args = parser.parse_args()

    fetch_all(limit=args.limit)