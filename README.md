# CineSense — Hybrid Deep Learning Movie Recommender with Explainable Ranking

CineSense is a hybrid movie recommendation engine built on the MovieLens 25M dataset and TMDB metadata. It combines collaborative filtering, graph-based re-ranking, and multimodal (text + poster image) embeddings for candidate generation, then explains every recommendation in plain language using an LLM. The system is served through a FastAPI backend with Redis caching and a React dashboard, closing the loop with real-time feedback logging for periodic retraining.

## Key results

| Metric | Content-based baseline | CineSense (hybrid) |
|---|---|---|
| NDCG@10 | 0.20 | 0.40 |
| Cold-start RMSE (movies with < 10 ratings) | — | 20% lower than collaborative-only |
| Retrieval latency, p95 | 300 ms (brute-force cosine) | 45 ms (FAISS HNSW) |
| Recall@10, ANN vs. exact search | — | 97% |
| Sustained concurrent inference throughput | — | 5,000+ requests |

Full methodology in [Evaluation](#evaluation-methodology) below.

## Architecture

```
MovieLens 25M + TMDB metadata
            |
            v
Text (SBERT) & image (CLIP) embeddings  +  user-item-actor-director graph
            |
            v
Candidate generation (two-tower + FAISS ANN)  +  Re-ranking (LightGCN + neural ranker)
            |
            v
Explainability layer (LLM-generated recommendation reasons via RAG)
            |
            v
Serving layer (FastAPI + Redis cache + FAISS index)
            |
            v
Frontend (React) --- interaction logs feed back into periodic retraining
```

## Tech stack

| Layer | Tools & libraries |
|---|---|
| Data | MovieLens 25M, TMDB API, pandas, pyarrow, requests |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`), CLIP (`openai/clip-vit-base-patch32`), Hugging Face `transformers` |
| Graph & ranking | PyTorch, LightGCN, NetworkX |
| Retrieval | FAISS (HNSW index) |
| Explainability / LLM | LangChain, Groq API, Llama 3.1 8B Instant |
| Serving | FastAPI, Uvicorn, Redis, Pydantic |
| Frontend | React, Vite, Axios |
| Infra & testing | Docker, docker-compose, Pytest |

## Project structure

```
cinesense/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── Dockerfile
├── docker-compose.yml
│
├── data/
│   ├── raw/                        # MovieLens 25M + TMDB dumps (gitignored)
│   ├── processed/                  # cleaned parquet tables
│   └── external/                   # cached TMDB posters and plot text
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline_content_based.ipynb
│   ├── 03_collaborative_filtering.ipynb
│   ├── 04_embedding_analysis.ipynb
│   └── 05_evaluation_report.ipynb
│
├── src/
│   ├── config.py                   # central paths, hyperparameters, env vars
│   │
│   ├── data/
│   │   ├── download.py             # fetch + unzip MovieLens 25M
│   │   ├── tmdb_client.py          # TMDB API wrapper (posters, plot text, cast)
│   │   └── preprocess.py           # clean, filter, merge into processed tables
│   │
│   ├── features/
│   │   ├── text_embeddings.py      # SBERT plot embeddings
│   │   ├── image_embeddings.py     # CLIP poster embeddings
│   │   └── graph_builder.py        # user-item-actor-director interaction graph
│   │
│   ├── models/
│   │   ├── content_based_baseline.py
│   │   ├── matrix_factorization.py # ALS / BPR baseline
│   │   ├── two_tower.py            # neural retrieval model
│   │   ├── lightgcn.py             # graph-based re-ranking
│   │   └── ranker.py               # final neural re-ranker
│   │
│   ├── retrieval/
│   │   └── faiss_index.py          # build + query the HNSW index
│   │
│   ├── explain/
│   │   ├── prompt_templates.py
│   │   └── llm_explainer.py        # RAG-style explanation generation
│   │
│   ├── serving/
│   │   ├── main.py                 # FastAPI app entrypoint
│   │   ├── cache.py                # Redis wrapper
│   │   ├── schemas.py              # Pydantic request/response models
│   │   └── dependencies.py
│   │
│   └── evaluation/
│       ├── metrics.py              # NDCG, RMSE, recall, coverage, diversity
│       └── benchmark_latency.py
│
├── frontend/
│   ├── package.json
│   ├── public/
│   │   └── index.html
│   └── src/
│       ├── App.jsx
│       ├── index.jsx
│       ├── api/client.js
│       └── components/
│           ├── SearchBar.jsx
│           ├── RecommendationCard.jsx
│           ├── FeedbackButtons.jsx
│           └── MetricsPanel.jsx
│
├── tests/
│   ├── test_preprocess.py
│   ├── test_embeddings.py
│   ├── test_faiss_index.py
│   ├── test_metrics.py
│   └── test_api.py
│
├── scripts/
│   ├── build_dataset.sh
│   ├── train_pipeline.sh
│   ├── build_index.sh
│   └── run_evaluation.sh
│
└── docs/
    ├── architecture.md
    └── evaluation_report.md
```

## Getting started

### Prerequisites
- Python 3.10+
- Node.js 18+
- Redis 7+
- A TMDB API key and a Groq API key

### Installation

```bash
git clone https://github.com/<your-username>/cinesense.git
cd cinesense
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in TMDB_API_KEY and GROQ_API_KEY
```

### Build the dataset

```bash
python -m src.data.download
python -m src.data.preprocess
```

### Train the models

```bash
python -m src.models.matrix_factorization
python -m src.features.text_embeddings
python -m src.features.image_embeddings
python -m src.models.two_tower
python -m src.models.lightgcn
python -m src.retrieval.faiss_index --build
```

### Run the API

```bash
uvicorn src.serving.main:app --reload --port 8000
```

### Run the frontend

```bash
cd frontend
npm install
npm run dev
```

### Or run everything with Docker

```bash
docker-compose up --build
```

## API reference

### `POST /recommendations`

Request:
```json
{ "user_id": 4213, "top_k": 10 }
```

Response:
```json
{
  "user_id": 4213,
  "recommendations": [
    {
      "movie_id": 858,
      "title": "The Godfather",
      "score": 0.94,
      "explanation": "Because you rated The Departed 5 stars and both share the same director style and crime-drama tone."
    }
  ]
}
```

### `POST /feedback`

Request:
```json
{ "user_id": 4213, "movie_id": 858, "feedback": "like" }
```

Logs the interaction for the next retraining cycle.

## Evaluation methodology

- Chronological 80/20 train/test split per user
- Metrics: NDCG@10, Recall@10, RMSE, catalog coverage, intra-list diversity
- Latency and throughput measured with `scripts/run_evaluation.sh` under simulated concurrent load

## Development timeline

| Week | Focus |
|---|---|
| 1 | Data ingestion (MovieLens 25M + TMDB), cleaning, EDA, content-based baseline |
| 2 | Collaborative filtering: matrix factorization and neural CF |
| 3 | Multimodal embeddings: SBERT plot text + CLIP posters, cold-start handling |
| 4 | Graph construction and LightGCN re-ranking |
| 5 | Two-tower retrieval model + FAISS HNSW indexing and latency benchmarking |
| 6 | LLM explanation layer (LangChain + Groq + Llama 3.1) |
| 7 | FastAPI + Redis serving layer, full offline evaluation suite, tests |
| 8 | React dashboard, feedback loop wiring, Docker packaging, final docs |

## Roadmap

- Online A/B testing framework
- MLflow model versioning with scheduled retraining via Airflow
- Multi-armed bandit exploration for new-item cold start

## License

MIT

## Acknowledgments

GroupLens (MovieLens 25M), TMDB, Hugging Face, Meta AI (FAISS), Groq
