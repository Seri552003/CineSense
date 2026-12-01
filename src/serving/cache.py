"""
Redis wrapper for response caching, explanation caching and feedback logging (Week 7).

Uses ``redis.asyncio`` with a shared connection pool. If Redis is unreachable
at start-up the service degrades to an in-process TTL/LRU cache and a local
JSONL feedback log instead of failing.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path

from src.config import FEEDBACK_LOG_PATH, FEEDBACK_STREAM, REDIS_MAX_CONNECTIONS, REDIS_URL
from src.utils import get_logger

logger = get_logger(__name__)


class MemoryBackend:
    name = "memory"

    def __init__(self, max_items: int = 100_000, feedback_path: Path = FEEDBACK_LOG_PATH):
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self.max_items = max_items
        self.feedback_path = feedback_path

    async def get(self, key: str):
        hit = self._data.get(key)
        if hit is None:
            return None
        expires, value = hit
        if expires and expires < time.time():
            self._data.pop(key, None)
            return None
        self._data.move_to_end(key)
        return value

    async def mget(self, keys: list[str]):
        return [await self.get(k) for k in keys]

    async def set(self, key: str, value: str, ex: int | None = None):
        self._data[key] = ((time.time() + ex) if ex else 0.0, value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)

    async def set_many(self, mapping: dict[str, str], ex: int | None = None):
        for k, v in mapping.items():
            await self.set(k, v, ex)

    async def incr(self, key: str) -> int:
        v = int(await self.get(key) or 0) + 1
        await self.set(key, str(v))
        return v

    async def log_feedback(self, event: dict) -> None:
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.feedback_path, "a") as f:
            f.write(json.dumps(event) + "\n")

    async def close(self) -> None:
        return None


class RedisBackend:
    name = "redis"

    def __init__(self, client):
        self.r = client

    async def get(self, key):
        return await self.r.get(key)

    async def mget(self, keys):
        return await self.r.mget(keys) if keys else []

    async def set(self, key, value, ex=None):
        await self.r.set(key, value, ex=ex)

    async def set_many(self, mapping, ex=None):
        async with self.r.pipeline(transaction=False) as pipe:
            for k, v in mapping.items():
                pipe.set(k, v, ex=ex)
            await pipe.execute()

    async def incr(self, key):
        return await self.r.incr(key)

    async def log_feedback(self, event: dict) -> None:
        await self.r.xadd(FEEDBACK_STREAM, {k: str(v) for k, v in event.items()}, maxlen=5_000_000, approximate=True)

    async def close(self) -> None:
        await self.r.aclose()


class Cache:
    def __init__(self, backend):
        self.backend = backend

    @property
    def name(self) -> str:
        return self.backend.name

    @classmethod
    async def connect(cls, url: str = REDIS_URL) -> "Cache":
        try:
            import redis.asyncio as redis

            client = redis.from_url(url, decode_responses=True, max_connections=REDIS_MAX_CONNECTIONS,
                                    socket_connect_timeout=2, health_check_interval=30)
            await client.ping()
            logger.info("Connected to Redis at %s", url)
            return cls(RedisBackend(client))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis unavailable (%s) - using in-process cache + JSONL feedback log", exc)
            return cls(MemoryBackend())

    async def get_json(self, key: str):
        raw = await self.backend.get(key)
        return json.loads(raw) if raw else None

    async def mget_json(self, keys: list[str]) -> list:
        return [json.loads(v) if v else None for v in await self.backend.mget(keys)]

    async def set_json(self, key: str, value, ttl: int | None = None) -> None:
        await self.backend.set(key, json.dumps(value), ex=ttl)

    async def set_many_json(self, mapping: dict, ttl: int | None = None) -> None:
        if mapping:
            await self.backend.set_many({k: json.dumps(v) for k, v in mapping.items()}, ex=ttl)

    async def get(self, key: str):
        return await self.backend.get(key)

    async def incr(self, key: str) -> int:
        return await self.backend.incr(key)

    async def log_feedback(self, event: dict) -> None:
        await self.backend.log_feedback(event)

    async def close(self) -> None:
        await self.backend.close()
