# CineSense — Hybrid Deep Learning Movie Recommender with Explainable Ranking

CineSense is a hybrid movie recommendation engine built on the MovieLens 25M dataset and TMDB metadata.

- **Retrieval:** a two-tower neural model whose item tower fuses SBERT plot embeddings and CLIP poster embeddings. Candidates come from a FAISS HNSW index over all 62K+ movies.
- **Re-ranking:** LightGCN graph embeddings over a user–item–director–actor–genre graph, combined by a neural re-ranker.
- **Explanations:** each recommendation is explained by an open-weight LLM on Groq (gpt-oss-20b by default; any Groq chat model, e.g. Llama, via `LLM_MODEL_NAME`), grounded in the user's own history.
- **Serving:** FastAPI with Redis caching and a React dashboard. Feedback is logged for periodic retraining.

## What each piece does

| Capability | Implementation | Measured by |
|---|---|---|
| Two-tower retrieval + LightGCN re-ranking on ML-25M, improving NDCG@10 | `src/models/two_tower.py`, `src/models/lightgcn.py`, `src/models/ranker.py`, `src/recommender.py` | `src/evaluation/offline_eval.py`: content baseline vs. two-tower vs. +LightGCN vs. full hybrid |
| SBERT + CLIP fused multimodal item representations for cold start | `src/features/{text,image}_embeddings.py`, `src/features/multimodal.py`, gated fusion in `two_tower.py`, hybrid MF in `matrix_factorization.py` | `artifacts/reports/cold_start.json`: RMSE on movies with < 10 training ratings, collaborative-only vs. multimodal |
| FAISS HNSW over 62K+ item embeddings | `src/retrieval/faiss_index.py` | `src/evaluation/benchmark_latency.py`: p50/p95/p99 vs. brute-force cosine and recall@10 vs. exact search, with an efSearch sweep |
| LLM explanation layer (open-weight LLM on Groq) behind FastAPI + Redis at 5K+ concurrency | `src/explain/`, `src/serving/` | `src/evaluation/load_test.py`: 5,000 concurrent connections, throughput, p95, error rate |

All results are written to `artifacts/reports/*.json`. `make evaluate` renders them into **[docs/evaluation_report.md](docs/evaluation_report.md)**.

### Validation run (synthetic data at ML-25M catalogue size)

The repo includes a synthetic data generator in MovieLens format. The run below used 62,423 movies and 8,000 users on a 4-vCPU machine, with the load generator on the same machine. It validates the retrieval and serving numbers, which depend on catalogue size and hardware rather than on rating semantics. NDCG and RMSE must be measured on the real ML-25M data with `make data train evaluate`.

| Check | Result |
|---|---|
| Retrieval p95, brute-force cosine → HNSW (efSearch=200, top-200, seen items filtered) | 2.01 ms → 0.34 ms (**−83%**) |
| HNSW recall@10 vs. exact search | **99.2%** |
| Load test: 5,000 concurrent connections, 100K requests, explanations on | **0 errors**, 2,670 req/s with a cold cache, 3,860 req/s with a warm cache |
| Server-side handler latency under load | p50 0.7 ms, p95 1–3 ms |

## Architecture

```
MovieLens 25M + TMDB (overview, poster, cast, director)
            |
            v
SBERT text (384-d) + CLIP poster (512-d) + genres ──> fused multimodal item vectors
User-item + item-director/actor/genre graph
            |
            v
Two-tower retrieval (gated multimodal item tower, history-pooled user tower)
   └─> FAISS HNSW top-200 (seen items filtered inside the graph search)
            |
            v
Re-ranking: LightGCN score + content sim + genre affinity + popularity + quality ──> neural listwise ranker
            |
            v
Explainability: RAG evidence from the user's own history ──> gpt-oss-20b on Groq (JSON mode), template fallback
            |
            v
FastAPI (thread-pooled numpy/FAISS, single-flight) + Redis (responses, explanations, feedback stream)
            |
            v
React dashboard ── like/dislike feedback ──> Redis stream ──> export_feedback ──> retraining
```

More detail on the design decisions is in [docs/architecture.md](docs/architecture.md).

## Tech stack

| Layer | Tools & libraries |
|---|---|
| Data | MovieLens 25M, TMDB API, pandas, pyarrow, requests |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`), CLIP (`openai/clip-vit-base-patch32`), Hugging Face `transformers` |
| Models | PyTorch: two-tower (in-batch softmax + logQ), LightGCN (BPR), biased MF, listwise neural ranker; scipy.sparse graph |
| Retrieval | FAISS `IndexHNSWFlat` (M=32, efConstruction=200) |
| Explainability / LLM | Groq API (OpenAI-compatible), gpt-oss-20b (configurable), httpx |
| Serving | FastAPI, Uvicorn, Redis (`redis.asyncio`), Pydantic v2 |
| Frontend | React 18, Vite, Axios |
| Infra & testing | Docker, docker compose, GitHub Actions, Pytest, aiohttp load generator |

## Project structure

```
cinesense/
├── src/
│   ├── config.py                   # paths, hyperparameters, env vars (CINESENSE_HOME redirects data/artifacts)
│   ├── pipeline.py                 # end-to-end orchestrator (real or --synthetic data)
│   ├── recommender.py              # shared inference: retrieve -> features -> rank (used by eval AND the API)
│   ├── utils.py
│   ├── data/
│   │   ├── download.py             # fetch + unzip MovieLens 25M
│   │   ├── preprocess.py           # clean, filter sparse users/items
│   │   ├── tmdb_client.py          # TMDB overview, poster, cast, director (cached, resumable)
│   │   ├── split.py                # items table + chronological train/val/test split per user
│   │   ├── loaders.py
│   │   └── synthetic.py            # MovieLens-format synthetic data for offline runs & CI
│   ├── features/
│   │   ├── text_embeddings.py      # SBERT plot/metadata embeddings
│   │   ├── image_embeddings.py     # CLIP poster embeddings (+ caption fallback)
│   │   ├── multimodal.py           # SBERT + CLIP + genre fusion
│   │   └── graph_builder.py        # user-item-actor-director-genre graph
│   ├── models/
│   │   ├── content_based_baseline.py
│   │   ├── matrix_factorization.py # collaborative-only vs. multimodal MF + cold-start report
│   │   ├── two_tower.py            # neural retrieval with gated multimodal fusion
│   │   ├── lightgcn.py             # graph re-ranking embeddings
│   │   └── ranker.py               # listwise neural re-ranker
│   ├── retrieval/faiss_index.py    # HNSW build / search with seen-item filtering
│   ├── explain/                    # RAG evidence + Groq LLM explanations
│   ├── serving/                    # FastAPI app, Redis cache, schemas, feedback export
│   └── evaluation/                 # metrics, offline eval, latency benchmark, load test, report
├── frontend/                       # React + Vite dashboard
├── notebooks/                      # EDA, baselines, CF/cold start, embeddings, evaluation
├── tests/                          # unit + end-to-end (synthetic pipeline, API, LLM mock)
├── scripts/                        # build_dataset / train_pipeline / build_index / run_evaluation
├── docs/                           # architecture + generated evaluation report
├── Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
```

## Getting started

### Prerequisites
- Python 3.10+ (3.11 recommended), Node.js 18+, Redis 7+ (or Docker)
- A TMDB API key (metadata and posters) and a Groq API key (LLM explanations; optional, since a template fallback is built in)
- About 8 GB RAM for the full ML-25M pipeline. A GPU speeds up CLIP and LightGCN but is not required.

### Installation

```bash
git clone https://github.com/<your-username>/cinesense.git
cd cinesense
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in TMDB_API_KEY and GROQ_API_KEY
```

### Two-minute demo (no downloads)

The demo runs the whole pipeline on synthetic MovieLens-format data, then serves it:

```bash
make demo          # API on http://localhost:8000  (docs at /docs)
make frontend      # in another terminal -> http://localhost:5173
```

### Full ML-25M pipeline

```bash
make data          # download, preprocess, TMDB metadata, chronological split
make train         # SBERT, CLIP, fusion, MF, two-tower, LightGCN, FAISS, ranker
make evaluate      # NDCG@10 table, cold-start RMSE, latency benchmark -> docs/evaluation_report.md
```

For a quicker first run, sample users with `python -m src.data.split --sample-users 20000`. To cap LightGCN training on CPU, set `LIGHTGCN_EPOCHS=5 LIGHTGCN_STEPS=300 make train`.

### Serve

```bash
make redis         # or any Redis 7 on localhost:6379
make serve         # uvicorn, 4 workers
make frontend
make load-test     # 5,000 concurrent connections; adds results to the report
```

### Or run everything with Docker

The API image is torch-free and mounts `./artifacts` read-only. On start it copies the serving artifacts onto the container's disk and memory-maps them, so one worker fits in about 0.5–0.8 GB even under 5,000 connections. `WEB_CONCURRENCY` sets the number of workers (default 1).

```bash
docker compose up --build
make load-test-docker   # 5,000 connections from inside the container
```

On Windows and macOS, run the load test inside the container (`load-test-docker`). On those platforms Uvicorn's Windows event loop and Docker Desktop's port forwarding can't hold 5,000 connections from the host.

### Retraining loop

```bash
make retrain       # export feedback from Redis -> fold into ratings -> retrain
```

## API reference

Interactive docs are served at `http://localhost:8000/docs`.

### `POST /recommendations`

Request:
```json
{ "user_id": 4213, "top_k": 10, "explain": true }
```
New users can pass seed movies instead: `{ "liked_movie_ids": [858, 1221], "top_k": 10 }`.

Response:
```json
{
  "user_id": 4213,
  "strategy": "hybrid",
  "recommendations": [
    {
      "movie_id": 858, "title": "Godfather, The (1972)", "rank": 1, "score": 5.96,
      "genres": ["Crime", "Drama"], "director": "Francis Ford Coppola",
      "poster_url": "https://image.tmdb.org/t/p/w342/....jpg",
      "explanation": "Because you rated The Departed 5★ and loved its crime-drama tone, this Coppola classic fits right in.",
      "signals": { "tt_score": 0.70, "gcn_score": 4.22, "content_sim": 0.47, "genre_affinity": 0.15 }
    }
  ],
  "explanation_source": "llm",
  "cached": false,
  "latency_ms": 12.4
}
```

### `POST /feedback`

```json
{ "user_id": 4213, "movie_id": 858, "feedback": "like" }
```
Feedback is appended to a Redis stream for the next retraining cycle, and the user's cached recommendations are invalidated.

### Other endpoints
`GET /movies/search?q=`, `GET /movies/{movie_id}`, `GET /users/{user_id}/history`, `GET /metrics` (offline report plus live latency and cache stats), `GET /health`.

## Evaluation methodology

- **Split:** chronological per user. Each user's last 20% of ratings are the test set, and the last 10% of the remainder is validation (used for ranker training and early stopping). No future interactions leak into training.
- **Ranking:** relevance means a test rating of 4 or higher. Already-seen movies are excluded. Metrics are NDCG@k, Recall@k, HitRate@k, MRR, catalogue coverage and intra-list diversity, on up to 10K sampled test users. Every model is scored with the same code path the API uses.
- **Cold start:** RMSE on test ratings of movies with fewer than 10 training ratings, comparing collaborative-only biased MF with MF whose item factors include the fused SBERT + CLIP vector.
- **Latency:** single query on a single thread, top-200 with seen items filtered. Brute-force exact cosine is compared against HNSW across efSearch values, along with ANN recall@10 against exact search.
- **Load:** an `aiohttp` generator holds 5,000 concurrent connections against the API (4 uvicorn workers plus Redis) and records throughput, p50/p95/p99 latency and error rate.

## Testing

```bash
make test    # 32 tests; runs the full pipeline on synthetic data, exercises the API, single-flight caching and LLM mock/fallback
```

## Roadmap

- Online A/B testing framework
- MLflow model versioning with scheduled retraining via Airflow
- Multi-armed bandit exploration for new-item cold start

## License

MIT

## Acknowledgments

GroupLens (MovieLens 25M), TMDB, Hugging Face, Meta AI (FAISS), Groq
