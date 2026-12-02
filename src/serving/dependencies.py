"""Shared application state and FastAPI dependency getters (Week 7)."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from fastapi import Request

from src.explain.llm_explainer import Explainer
from src.recommender import HybridRecommender
from src.serving.cache import Cache


@dataclass
class LiveStats:
    requests: int = 0
    cache_hits: int = 0
    errors: int = 0
    latencies_ms: deque = field(default_factory=lambda: deque(maxlen=10_000))

    def record(self, ms: float, cached: bool) -> None:
        self.requests += 1
        self.cache_hits += int(cached)
        self.latencies_ms.append(ms)

    def snapshot(self) -> dict:
        lat = np.asarray(self.latencies_ms) if self.latencies_ms else np.zeros(1)
        return {"requests": self.requests, "cache_hits": self.cache_hits, "errors": self.errors,
                "cache_hit_ratio": self.cache_hits / self.requests if self.requests else 0.0,
                "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                "p99_ms": float(np.percentile(lat, 99))}


@dataclass
class AppState:
    rec: HybridRecommender
    cache: Cache
    explainer: Explainer
    stats: LiveStats = field(default_factory=LiveStats)
    inflight: dict[str, asyncio.Future] = field(default_factory=dict)


def get_state(request: Request) -> AppState:
    return request.app.state.cinesense
