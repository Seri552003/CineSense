"""
Central configuration for the CineSense recommender pipeline.

Every module (data, features, models, serving) reads paths and
hyperparameters from here so there is a single source of truth.

Set ``CINESENSE_HOME`` to redirect all data/ and artifacts/ paths to another
directory (used by the test-suite and by the synthetic smoke-test pipeline so
they never clobber real MovieLens data).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
HOME_DIR = Path(os.getenv("CINESENSE_HOME", str(ROOT_DIR))).resolve()

DATA_DIR = HOME_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
POSTER_DIR = EXTERNAL_DIR / "posters"

ARTIFACTS_DIR = HOME_DIR / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "models"
EMBEDDING_DIR = ARTIFACTS_DIR / "embeddings"
INDEX_DIR = ARTIFACTS_DIR / "faiss_index"
SERVING_DIR = ARTIFACTS_DIR / "serving"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
DOCS_DIR = ROOT_DIR / "docs"

for _dir in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR, MODEL_DIR, EMBEDDING_DIR, INDEX_DIR, SERVING_DIR, REPORTS_DIR):
    try:
        _dir.mkdir(parents=True, exist_ok=True)
    except OSError:  # read-only container mounts are fine for serving
        pass

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
MOVIELENS_ZIP_NAME = "ml-25m.zip"
MOVIELENS_DIR_NAME = "ml-25m"

TMDB_API_BASE_URL = "https://api.themoviedb.org/3"
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w342"

GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary",
    "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western", "(no genres listed)",
]

POSITIVE_RATING = 4.0       # ratings >= this count as a positive interaction
COLD_START_THRESHOLD = 10   # items with fewer train ratings than this are "cold"
TEST_RATIO = 0.2            # chronological per-user hold-out (80/20)
VAL_RATIO = 0.1             # last 10% of each user's train slice -> ranker/early stopping

# ---------------------------------------------------------------------------
# Embedding models
# ---------------------------------------------------------------------------
SBERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SBERT_DIM = 384
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_DIM = 512
EMBEDDING_DIM = CLIP_DIM
CONTENT_DIM = 256           # fused multimodal item vector
MODALITY_WEIGHTS = {"text": 1.0, "image": 0.7, "genre": 0.5}

# ---------------------------------------------------------------------------
# Retrieval / ranking
# ---------------------------------------------------------------------------
TWO_TOWER_EMBED_DIM = 128
TWO_TOWER_HIDDEN_DIM = 256
TWO_TOWER_HISTORY_LEN = 50
TWO_TOWER_TEMPERATURE = 0.05
TWO_TOWER_ID_DROPOUT = 0.2  # randomly hide item IDs so the content path learns cold-start
TWO_TOWER_EPOCHS = int(os.getenv("TWO_TOWER_EPOCHS", 3))
TWO_TOWER_BATCH_SIZE = 4096
TWO_TOWER_LR = 2e-3

FAISS_INDEX_TYPE = "HNSW32"
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = int(os.getenv("HNSW_EF_SEARCH", 200))
FAISS_TOP_K = 200        # candidates pulled from the retrieval stage
FINAL_TOP_K = 10         # final ranked list length shown to the user

LIGHTGCN_NUM_LAYERS = 3
LIGHTGCN_EMBED_DIM = 64
LIGHTGCN_EPOCHS = int(os.getenv("LIGHTGCN_EPOCHS", 20))
LIGHTGCN_BATCH_SIZE = 8192
LIGHTGCN_LR = 1e-3
LIGHTGCN_REG = 1e-4
LIGHTGCN_TOP_CAST = 3

MF_EMBED_DIM = 64
MF_EPOCHS = int(os.getenv("MF_EPOCHS", 8))
MF_BATCH_SIZE = 8192
MF_LR = 3e-3
MF_REG = 0.02
# Hybrid MF: an item's ID embedding gets weight n/(n+K) by train-rating count n, and its content
# embedding gets the remaining 1 - n/(n+K). Chosen on validation RMSE (ML-25M sweep).
MF_SHRINK_K = 20.0
MF_CONVEX_BLEND = True

RANKER_HIDDEN = (64, 32)
RANKER_EPOCHS = int(os.getenv("RANKER_EPOCHS", 15))
RANKER_TRAIN_USERS = 20000

# ---------------------------------------------------------------------------
# LLM explanation layer
# ---------------------------------------------------------------------------
LLM_PROVIDER = "groq"
# Any Groq chat model id. gpt-oss models are reasoning models: their hidden reasoning counts toward
# LLM_MAX_TOKENS, so the explainer asks them for low reasoning effort.
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-20b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_API_URL = os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1/chat/completions")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", 8))
LLM_MAX_CONCURRENCY = int(os.getenv("LLM_MAX_CONCURRENCY", 16))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 1500))

# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
REDIS_MAX_CONNECTIONS = int(os.getenv("REDIS_MAX_CONNECTIONS", 512))
API_HOST = "0.0.0.0"
API_PORT = 8000
CACHE_TTL_SECONDS = 60 * 30  # 30 minutes
EXPLANATION_TTL_SECONDS = 60 * 60 * 24
# Responses whose explanations fell back to the template (LLM busy or rate-limited) are cached
# only briefly, so the user gets LLM text on a later request.
DEGRADED_CACHE_TTL_SECONDS = 60
# Memory-map serving arrays (workers share pages). Set SERVING_MMAP=0 to load them into RAM instead,
# (The Docker entrypoint copies artifacts onto the container's disk first, so mmap stays fast there.)
SERVING_MMAP = os.getenv("SERVING_MMAP", "1") != "0"
FEEDBACK_STREAM = "cinesense:feedback"
FEEDBACK_LOG_PATH = DATA_DIR / "feedback" / "feedback.jsonl"
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
TRAIN_TEST_SPLIT_RATIO = 1 - TEST_RATIO
RANDOM_SEED = 42
EVAL_K_VALUES = [5, 10, 20]
EVAL_MAX_USERS = int(os.getenv("EVAL_MAX_USERS", 10000))
