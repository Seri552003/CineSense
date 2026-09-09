"""
Clean and merge the raw MovieLens 25M tables into processed ratings/movies
tables ready for feature engineering.

Usage:
    python -m src.data.preprocess
"""

import logging

import pandas as pd

from src.config import MOVIELENS_DIR_NAME, PROCESSED_DIR, RAW_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ML_DIR = RAW_DIR / MOVIELENS_DIR_NAME


def load_ratings() -> pd.DataFrame:
    path = ML_DIR / "ratings.csv"
    logger.info("Loading ratings from %s", path)
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    return df


def load_movies() -> pd.DataFrame:
    path = ML_DIR / "movies.csv"
    logger.info("Loading movies from %s", path)
    df = pd.read_csv(path)
    df["genres"] = df["genres"].str.split("|")
    return df


def load_links() -> pd.DataFrame:
    path = ML_DIR / "links.csv"
    logger.info("Loading links from %s", path)
    return pd.read_csv(path, dtype={"tmdbId": "Int64"})


def filter_sparse_users_items(
    ratings: pd.DataFrame, min_user_ratings: int = 5, min_item_ratings: int = 5
) -> pd.DataFrame:
    """Drop users and items below a minimum interaction count to reduce noise."""
    user_counts = ratings["userId"].value_counts()
    item_counts = ratings["movieId"].value_counts()

    keep_users = user_counts[user_counts >= min_user_ratings].index
    keep_items = item_counts[item_counts >= min_item_ratings].index

    before = len(ratings)
    ratings = ratings[ratings["userId"].isin(keep_users) & ratings["movieId"].isin(keep_items)]
    logger.info("Filtered ratings: %d -> %d rows", before, len(ratings))
    return ratings


def main() -> None:
    ratings = load_ratings()
    movies = load_movies()
    links = load_links()

    ratings = filter_sparse_users_items(ratings)
    movies = movies.merge(links, on="movieId", how="left")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ratings.to_parquet(PROCESSED_DIR / "ratings_clean.parquet", index=False)
    movies.to_parquet(PROCESSED_DIR / "movies_clean.parquet", index=False)

    logger.info(
        "Saved processed data: %d ratings, %d movies -> %s",
        len(ratings), len(movies), PROCESSED_DIR,
    )


if __name__ == "__main__":
    main()
