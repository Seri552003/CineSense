# CineSense evaluation report

_Generated 2026-12-08T19:33:24+00:00 by `python -m src.evaluation.report` from `artifacts/reports/*.json`._

## Headline numbers

| Claim | Measured |
|---|---|
| NDCG@10 lift, full hybrid vs. two-tower retrieval alone | 20.0% |
| Cold-start RMSE reduction (items < 10 train ratings) | 6.6% |
| Retrieval p95 latency reduction, HNSW vs. brute force | 77.9% |
| HNSW recall@10 vs. exact search | 99.1% |
| Items indexed | 62423 |
| Concurrent connections sustained (error rate) | 5000 (0.0%) |

## Ranking quality (test split)

10000 sampled test users; relevance = test rating >= 4.0; train+val history excluded.

| Model | NDCG@10 | Recall@10 | HitRate@10 | MRR@10 | Coverage@10 | Diversity@10 |
|---|---|---|---|---|---|---|
| popularity | 0.0558 | 0.0622 | 0.2665 | 0.1063 | 0.003 | 0.868 |
| content_baseline | 0.0052 | 0.0053 | 0.0293 | 0.0123 | 0.441 | 0.702 |
| two_tower | 0.1079 | 0.1187 | 0.4497 | 0.2022 | 0.043 | 0.897 |
| two_tower+lightgcn | 0.1011 | 0.1141 | 0.4207 | 0.1804 | 0.021 | 0.901 |
| cinesense_hybrid | 0.1294 | 0.1405 | 0.5024 | 0.2400 | 0.039 | 0.886 |

### Ranker hold-out (validation lists, within the 200 candidates)

| Scorer | NDCG@10 |
|---|---|
| two_tower | 0.1162 |
| two_tower+lightgcn | 0.1054 |
| ranker | 0.1359 |

## Cold-start rating prediction

4926707 test ratings, 86876 on cold items, 5736 on items never seen in training.

| Model | RMSE (all) | RMSE (cold) | RMSE (unseen) |
|---|---|---|---|
| Collaborative-only MF | 0.8128 | 0.9783 | 0.9704 |
| MF + SBERT/CLIP multimodal | 0.8098 | 0.9138 | 0.9026 |

## Retrieval latency (single query, single thread)

62423 items x 128-d, top-200, 2000 queries.

| Method | p50 ms | p95 ms | p99 ms | recall@10 vs exact |
|---|---|---|---|---|
| Brute-force cosine | 1.748 | 2.317 | 2.568 | 100% |
| HNSW efSearch=200 | 0.295 | 0.512 | 0.605 | 99.1% |
| HNSW efSearch=256 | 0.351 | 0.512 | 0.655 | 99.4% |
| HNSW efSearch=512 | 0.820 | 1.000 | 1.167 | 99.9% |

## Load test

`5000` concurrent connections, 100000 requests, explain=True.

| Throughput (req/s) | p50 ms | p95 ms | p99 ms | Error rate | Cache hit ratio |
|---|---|---|---|---|---|
| 221 | 26357.3 | 28975.1 | 29720.8 | 0.0% | 34.5% |
