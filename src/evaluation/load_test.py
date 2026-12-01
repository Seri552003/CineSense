"""
Concurrent load test for the FastAPI service (Week 7).

Holds ``--concurrency`` connections open at once (default 5,000), split across
``--processes`` client processes so the load generator itself is not the
bottleneck, and keeps every connection busy issuing ``POST /recommendations``
for random known users until ``--requests`` have completed. Reports
throughput, client-observed latency percentiles, error rate and cache hit
ratio, and writes ``artifacts/reports/load_test.json``.

Raise the open-file limit first (``ulimit -n 65535``) - each connection is a socket.
For the most faithful numbers run the generator on a different machine than the API.

Usage:
    python -m src.evaluation.load_test --url http://localhost:8000 --concurrency 5000 --requests 100000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import random
import time

import aiohttp
import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, SERVING_DIR
from src.evaluation.metrics import latency_summary
from src.utils import get_logger, save_json

logger = get_logger(__name__)


async def _client(url: str, concurrency: int, total: int, explain: bool, pool: list[int], seed: int,
                  start_at: float) -> dict:
    rng = random.Random(seed)
    latencies: list[float] = []
    statuses: dict[str, int] = {}
    cache_hits = 0
    remaining = total
    connector = aiohttp.TCPConnector(limit=concurrency, limit_per_host=concurrency, ttl_dns_cache=300)
    timeout = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(base_url=url, connector=connector, timeout=timeout) as session:
        await asyncio.sleep(max(0.0, start_at - time.time()))  # all processes start together

        async def worker() -> None:
            nonlocal remaining, cache_hits
            while remaining > 0:
                remaining -= 1
                body = {"user_id": rng.choice(pool), "top_k": 10, "explain": explain}
                t0 = time.perf_counter()
                try:
                    async with session.post("/recommendations", json=body) as r:
                        payload = await r.read()
                        ms = (time.perf_counter() - t0) * 1000
                        statuses[str(r.status)] = statuses.get(str(r.status), 0) + 1
                        if r.status == 200:
                            latencies.append(ms)
                            cache_hits += b'"cached":true' in payload
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    statuses[type(exc).__name__] = statuses.get(type(exc).__name__, 0) + 1

        t_start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - t_start
    return {"latencies": latencies, "statuses": statuses, "cache_hits": cache_hits, "wall": wall}


def _proc(args) -> dict:
    return asyncio.run(_client(*args))


def run(url: str, concurrency: int, total: int, explain: bool, n_users: int, processes: int) -> dict:
    user_ids = pd.read_parquet(SERVING_DIR / "user_map.parquet")["userId"].tolist()
    random.seed(0)
    pool = random.sample(user_ids, min(n_users, len(user_ids)))
    processes = max(1, min(processes, concurrency))
    start_at = time.time() + 3.0
    conc = [concurrency // processes + (j < concurrency % processes) for j in range(processes)]
    reqs = [total // processes + (j < total % processes) for j in range(processes)]
    jobs = [(url, conc[j], reqs[j], explain, pool, j, start_at) for j in range(processes)]

    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(processes) as p:
        parts = p.map(_proc, jobs)
    wall = max(part["wall"] for part in parts) or (time.perf_counter() - t0)

    latencies = np.concatenate([np.asarray(part["latencies"]) for part in parts])
    statuses: dict[str, int] = {}
    for part in parts:
        for k, v in part["statuses"].items():
            statuses[k] = statuses.get(k, 0) + v
    ok = int(len(latencies))
    errors = total - ok
    return {
        "url": url, "concurrency": concurrency, "client_processes": processes, "requests": total,
        "successful": ok, "errors": errors, "error_rate": errors / total if total else 0.0,
        "status_counts": statuses, "wall_seconds": wall, "throughput_rps": ok / wall if wall else 0.0,
        "cache_hit_ratio": sum(p["cache_hits"] for p in parts) / ok if ok else 0.0,
        "distinct_users": len(pool), "explain": explain, "latency": latency_summary(latencies.tolist()),
    }


def main(url: str, concurrency: int, total: int, explain: bool, n_users: int, processes: int) -> dict:
    report = run(url, concurrency, total, explain, n_users, processes)
    save_json(report, REPORTS_DIR / "load_test.json")
    lat = report["latency"]
    logger.info("%d concurrent | %d/%d ok | %.0f req/s | p50=%.1fms p95=%.1fms p99=%.1fms | errors=%.2f%% | cache hits=%.0f%%",
                concurrency, report["successful"], total, report["throughput_rps"], lat.get("p50_ms", 0),
                lat.get("p95_ms", 0), lat.get("p99_ms", 0), 100 * report["error_rate"], 100 * report["cache_hit_ratio"])
    print(json.dumps({k: v for k, v in report.items() if k != "latency"} | {"latency": lat}, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--concurrency", type=int, default=5000)
    p.add_argument("--requests", type=int, default=100000)
    p.add_argument("--users", type=int, default=20000, help="size of the random user pool")
    p.add_argument("--processes", type=int, default=4, help="client processes generating load")
    p.add_argument("--explain", action="store_true", help="request explanations (LLM if GROQ_API_KEY is set)")
    a = p.parse_args()
    main(a.url, a.concurrency, a.requests, a.explain, a.users, a.processes)
