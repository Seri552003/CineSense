# CineSense architecture and design decisions

## Pipeline

| Stage | Module | Output |
|---|---|---|
| Ingest | `src/data/download.py`, `preprocess.py`, `tmdb_client.py` | `ratings_clean`, `movies_clean`, `tmdb_metadata` parquet |
| Split | `src/data/split.py` | `items` (62K, contiguous `iidx`), `user_map`, chronological `train` / `val` / `test` |
| Text | `src/features/text_embeddings.py` | SBERT `all-MiniLM-L6-v2`, 384-d, one document per movie (title, genres, overview, director, cast) |
| Image | `src/features/image_embeddings.py` | CLIP ViT-B/32 poster vectors, 512-d. Movies without a poster get CLIP's text embedding of a poster caption (same joint space). |
| Fusion | `src/features/multimodal.py` | Weighted concatenation of L2-normalised text, image and genre vectors, then PCA to 256-d |
| Cold-start MF | `src/models/matrix_factorization.py` | Collaborative-only vs. multimodal biased MF, plus the cold-start RMSE report |
| Retrieval | `src/models/two_tower.py` | 128-d user and item vectors |
| Graph | `src/features/graph_builder.py`, `src/models/lightgcn.py` | 64-d LightGCN user and item vectors |
| Index | `src/retrieval/faiss_index.py` | HNSW32 over the item vectors |
| Ranker | `src/models/ranker.py` | 9-feature MLP, exported to numpy |
| Serve | `src/recommender.py`, `src/serving/*` | FastAPI + Redis |

## Why two-tower + LightGCN

The two models are good at different things.

- **The two-tower model is fast and cold-start capable.** Its item tower reads content features, so all 62K movies get an embedding, including the roughly half of the catalogue with few or no ratings. And because scoring is a dot product, it can be served from an ANN index.
- **LightGCN captures higher-order collaborative signal** ("users who liked what your neighbours liked") that a dot-product retriever under-uses. It's too expensive to score against the whole catalogue per request, but cheap on 200 candidates.

The re-ranker learns how to combine them with content, genre affinity, popularity and quality features. The ablation table in the evaluation report (two-tower, then + LightGCN, then + ranker) shows how much each stage adds.

### Two-tower details

- **Item tower:** `[item-ID embedding ; gated fusion(text, image, genres)]` → MLP → L2 norm. The gate is a per-item softmax over modalities, and the image logit is masked to −∞ when a movie has no CLIP vector. Item IDs are hidden for 20% of training samples, and always for movies with no training interactions, so the content path alone produces useful vectors.
- **User tower:** user-ID embedding plus the mean of the last 50 positive items. The target item is masked out of the history during training to prevent leakage. At serving time the history includes train and val.
- **Loss:** in-batch sampled softmax with temperature 0.05 and logQ correction for popularity bias. Accidental hits (the same item twice in a batch) are masked.

### LightGCN details

- **Graph:** the graph contains users, items and metadata entities (directors, top-3 cast, genres; entities attached to only one movie are dropped).
  - Its edges are user–item positives (rating ≥ 4) plus item–entity links.
  - The entity edges let embeddings reach movies that nobody has rated.
- **Model:** K=3 propagation layers with no transforms or non-linearities; the final embedding is the mean over layers. Trained with BPR loss against uniform negatives.
- **Adjacency:** built with scipy.sparse rather than NetworkX, which can't handle ~12M edges efficiently.

## Why FAISS HNSW rather than IVF

- **Fits the catalogue size:** at 62K × 128-d the whole index fits in memory and HNSW gives the best latency/recall trade-off without training a quantiser. IVF needs a k-means step and `nprobe` tuning, and pays off mainly at millions of vectors.
- **Seen items are filtered inside the graph search** with an `IDSelectorNot(IDSelectorBatch(seen))`, so the search depth stays at 200 regardless of how many movies a user has rated. Without this, heavy raters would need `k = 200 + |history|` and much higher efSearch.
- **efSearch = 200** (the smallest value FAISS allows for k=200). The benchmark sweeps 200/256/512 and reports recall@10 against exact search for each.

## Ranker

The ranker is trained on validation interactions using the train-only pipeline: user vectors and histories come from the train slice. For each user it scores the 200 two-tower candidates using these features:

- two-tower score and LightGCN score
- content cosine to the user's rating-weighted multimodal profile
- genre affinity
- log popularity and Bayesian mean rating
- log retrieval rank, cold-item flag and log history length

The loss is listwise softmax cross-entropy, which spreads the target over each list's positives. The weights are exported to `ranker.npz` and evaluated in numpy, so the serving image has no torch.

## Explanations (RAG + LLM)

1. **Retrieve evidence.** For each recommended movie, find the user's liked movies closest to it in the multimodal space. Then compute shared directors, cast and genres, and collect the model signals.
2. **Generate.** Make one JSON-mode call per request to an open-weight LLM on Groq (gpt-oss-20b by default), with an explicit instruction to use only the evidence provided. The call is bounded by a semaphore (`LLM_MAX_CONCURRENCY`) and a timeout.
3. **Fall back on failure.** If there is no key, or the call times out, gets rate-limited or returns bad JSON, use a deterministic, evidence-grounded template sentence. The API never blocks on the LLM.
4. **Cache.** Explanations are cached in Redis per (user, movie) for 24 hours. Recommendation lists are cached for 30 minutes, keyed by a per-user version number that feedback increments.

## Serving for 5K+ concurrent requests

- **Async I/O:** the event loop only does I/O (Redis, Groq). FAISS search and numpy feature building run in the thread pool, and both release the GIL.
- **Single-flight:** identical concurrent cache misses share one computation. The tests check that 200 simultaneous requests produce exactly one explanation build.
- **Cache-hit fast path:** the cached JSON is spliced into the response without being parsed, validated or re-serialised.
- **Shared memory:** large arrays are `np.load(mmap_mode="r")`, so uvicorn workers share pages. `faiss.omp_set_num_threads(1)` makes concurrency come from requests rather than intra-query threads.
- **Redis:** a pooled `redis.asyncio` client with pipelined multi-key writes and an append-only feedback stream. If Redis is down, the API degrades to an in-process LRU cache and a JSONL feedback log.

## Feedback loop

`POST /feedback` → Redis stream `cinesense:feedback` → `python -m src.serving.export_feedback` → `data/processed/feedback.parquet` → `src.data.split` folds it into the ratings (like = 5★, dislike = 1★) → retrain. `make retrain` runs the whole loop.
