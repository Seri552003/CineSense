"""
Export logged API feedback (Redis stream + local JSONL fallback) to
``data/processed/feedback.parquet`` so the next ``src.data.split`` run folds
it into the training data - closing the retraining loop.

Usage:
    python -m src.serving.export_feedback
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import FEEDBACK_LOG_PATH, FEEDBACK_STREAM, PROCESSED_DIR, REDIS_URL
from src.utils import get_logger

logger = get_logger(__name__)


def read_redis_stream(url: str = REDIS_URL) -> list[dict]:
    try:
        import redis

        r = redis.from_url(url, decode_responses=True, socket_connect_timeout=2)
        return [fields for _, fields in r.xrange(FEEDBACK_STREAM)]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read Redis stream (%s)", exc)
        return []


def read_jsonl() -> list[dict]:
    if not FEEDBACK_LOG_PATH.exists():
        return []
    with open(FEEDBACK_LOG_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> pd.DataFrame:
    events = read_redis_stream() + read_jsonl()
    df = pd.DataFrame(events, columns=["user_id", "movie_id", "feedback", "ts"])
    if not df.empty:
        df = df.astype({"user_id": int, "movie_id": int, "ts": int}).sort_values("ts")
        df = df.drop_duplicates(["user_id", "movie_id"], keep="last")
    df.to_parquet(PROCESSED_DIR / "feedback.parquet", index=False)
    logger.info("Exported %d feedback events -> %s", len(df), PROCESSED_DIR / "feedback.parquet")
    return df


if __name__ == "__main__":
    main()
