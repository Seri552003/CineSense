"""
Central configuration for the CineSense recommender pipeline.

Every module (data, features, models, serving) reads paths and
hyperparameters from here so there is a single source of truth.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
MODEL_DIR = ROOT_DIR / "models"
INDEX_DIR = ROOT_DIR / "artifacts" / "faiss_index"

for _dir in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR, MODEL_DIR, INDEX_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
MOVIELENS_ZIP_NAME = "ml-25m.zip"
MOVIELENS_DIR_NAME = "ml-25m"

TMDB_API_BASE_URL = "https://api.themoviedb.org/3"
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w342"

# ---------------------------------------------------------------------------
# Embedding models
# ---------------------------------------------------------------------------
SBERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512

# ---------------------------------------------------------------------------
# Retrieval / ranking
# ---------------------------------------------------------------------------
TWO_TOWER_EMBED_DIM = 128
FAISS_INDEX_TYPE = "HNSW32"
FAISS_TOP_K = 200        # candidates pulled from the retrieval stage
FINAL_TOP_K = 10         # final ranked list length shown to the user

LIGHTGCN_NUM_LAYERS = 3
LIGHTGCN_EMBED_DIM = 64

# ---------------------------------------------------------------------------
# LLM explanation layer
# ---------------------------------------------------------------------------
LLM_PROVIDER = "groq"
LLM_MODEL_NAME = "llama-3.1-8b-instant"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
API_HOST = "0.0.0.0"
API_PORT = 8000
CACHE_TTL_SECONDS = 60 * 30  # 30 minutes

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
TRAIN_TEST_SPLIT_RATIO = 0.8
RANDOM_SEED = 42
EVAL_K_VALUES = [5, 10, 20]
