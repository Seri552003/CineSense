# CineSense evaluation report

This file is **generated**. After training on MovieLens 25M, run:

```bash
make evaluate      # offline_eval + benchmark_latency + report
make load-test     # with the API running; appends the load-test section
```

`python -m src.evaluation.report` collects `artifacts/reports/*.json` into this page, covering:

- NDCG@k, Recall@k and HitRate@k for popularity, the content baseline, two-tower, two-tower + LightGCN and the full hybrid
- cold-start RMSE
- retrieval latency (brute force vs. HNSW across an efSearch sweep)
- load-test throughput and latency

It also writes `artifacts/serving/metrics.json`, which the dashboard reads.

## Validation run (synthetic data, 62,423 movies × 8,000 users, 4 vCPU)

These numbers come from the synthetic MovieLens-format generator. They validate the retrieval and serving stack at the real catalogue size. They are not ML-25M ranking-quality results.

### Retrieval latency (single query, single thread, top-200, seen items filtered)

| Method | p50 ms | p95 ms | recall@10 vs. exact |
|---|---|---|---|
| Brute-force cosine | 0.586 | 2.013 | 100% |
| HNSW efSearch=200 | 0.232 | 0.343 | 99.2% |
| HNSW efSearch=256 | 0.303 | 0.430 | 99.5% |
| HNSW efSearch=512 | 0.656 | 0.915 | 99.8% |

### Load test: 5,000 concurrent connections, 100,000 requests, explanations on

The load generator ran on the same 4 vCPUs as the API, so client-observed latency is dominated by CPU queueing. Server-side handler latency was p50 0.7 ms and p95 1–3 ms.

| Cache state | Throughput | p50 | p95 | Errors |
|---|---|---|---|---|
| Cold start (89% hits by the end of the run) | 2,672 req/s | 1.37 s | 4.86 s | 0 |
| Warm | 3,860 req/s | 0.87 s | 3.54 s | 0 |
