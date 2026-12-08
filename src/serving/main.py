"""
FastAPI application entrypoint (Week 7).

    POST /recommendations   hybrid recs (+ LLM explanations), Redis-cached
    POST /feedback          log like/dislike/watched/skip for retraining
    GET  /movies/search     title search (for seeding cold-start users)
    GET  /movies/{id}       movie metadata
    GET  /users/{id}/history recent ratings
    GET  /metrics           offline evaluation + live latency / cache stats
    GET  /health

Concurrency design: the event loop only does I/O (Redis, Groq). CPU work
(FAISS search, feature building, ranking) runs in the thread pool; FAISS and
numpy release the GIL. Identical concurrent cache misses are coalesced
(single-flight) so a burst for one user computes once. Run several uvicorn
workers; the large arrays are memory-mapped so workers share pages.

Run:
    uvicorn src.serving.main:app --host 0.0.0.0 --port 8000 --workers 4
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import asynccontextmanager

import faiss
from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from src.config import (CACHE_TTL_SECONDS, CORS_ORIGINS, DEGRADED_CACHE_TTL_SECONDS, EXPLANATION_TTL_SECONDS,
                        SERVING_DIR)
from src.explain.llm_explainer import Explainer
from src.recommender import HybridRecommender
from src.serving.cache import Cache
from src.serving.dependencies import AppState, get_state
from src.serving.schemas import (FeedbackRequest, FeedbackResponse, HealthResponse, HistoryItem, Movie,
                                 RecommendationRequest, RecommendationResponse, RecommendedMovie)
from src.utils import get_logger, load_json

logger = get_logger(__name__)
CACHE_VERSION = "v1"


def create_app(rec: HybridRecommender | None = None, cache: Cache | None = None,
               explainer: Explainer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        faiss.omp_set_num_threads(1)  # parallelism comes from requests, not intra-query threads
        r = rec or HybridRecommender.load()
        c = cache or await Cache.connect()
        e = explainer or Explainer(r)
        app.state.cinesense = AppState(rec=r, cache=c, explainer=e)
        logger.info("CineSense ready: %d items, %d users, cache=%s, llm=%s, ranker=%s",
                    r.n_items, len(r.user_index), c.name, e.llm_enabled, r.ranker is not None)
        yield
        await e.aclose()
        await c.close()

    app = FastAPI(title="CineSense", version="1.0.0", lifespan=lifespan,
                  description="Hybrid two-tower + LightGCN movie recommender with LLM explanations")
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

    # ------------------------------------------------------------------ helpers
    async def compute(state: AppState, req: RecommendationRequest, uidx: int | None,
                      seed_iidx: list[int]) -> dict:
        rec = state.rec
        if uidx is None and not seed_iidx:
            recs, profile = rec.popular(req.top_k), rec.profile(None)
            strategy = "popular"
        else:
            recs, profile = await run_in_threadpool(rec.recommend, uidx, seed_iidx or None, req.top_k)
            strategy = "hybrid" if uidx is not None else "seeded"

        explanations, source = {}, "none"
        if req.explain and recs:
            user_key = req.user_id if req.user_id is not None else "anon"
            keys = [f"expl:{CACHE_VERSION}:{user_key}:{rec.movie(r.iidx)['movie_id']}" for r in recs]
            cached = await state.cache.mget_json(keys) if not seed_iidx else [None] * len(recs)
            missing = [r for r, c in zip(recs, cached) if c is None]
            explanations = {rec.movie(r.iidx)["movie_id"]: c for r, c in zip(recs, cached) if c is not None}
            source = "cache"
            if missing:
                generated, gen_source = await state.explainer.explain(profile, missing)
                explanations.update(generated)
                source = gen_source if len(missing) == len(recs) else "mixed"
                if not seed_iidx and gen_source == "llm":  # templates are cheap; only cache LLM text
                    await state.cache.set_many_json(
                        {f"expl:{CACHE_VERSION}:{user_key}:{mid}": text for mid, text in generated.items()},
                        EXPLANATION_TTL_SECONDS)

        items = []
        for rank, r in enumerate(recs, start=1):
            m = rec.movie(r.iidx)
            items.append({**m, "rank": rank, "score": round(r.score, 6),
                          "explanation": explanations.get(m["movie_id"]),
                          "signals": {k: round(v, 4) for k, v in r.signals.items()}})
        return {"user_id": req.user_id, "strategy": strategy, "recommendations": items,
                "explanation_source": source}

    async def single_flight(state: AppState, key: str, factory):
        fut = state.inflight.get(key)
        if fut is not None:
            return await asyncio.shield(fut)
        fut = asyncio.get_running_loop().create_future()
        state.inflight[key] = fut
        try:
            result = await factory()
            fut.set_result(result)
            return result
        except Exception as exc:
            fut.set_exception(exc)
            fut.exception()  # mark retrieved so waiters-less failures don't warn
            raise
        finally:
            state.inflight.pop(key, None)

    # ---------------------------------------------------------------- routes
    @app.get("/health", response_model=HealthResponse)
    async def health(state: AppState = Depends(get_state)):
        return HealthResponse(status="ok", cache_backend=state.cache.name, n_items=state.rec.n_items,
                              n_users=len(state.rec.user_index), llm_enabled=state.explainer.llm_enabled,
                              ranker_loaded=state.rec.ranker is not None)

    @app.post("/recommendations", response_model=RecommendationResponse)
    async def recommendations(req: RecommendationRequest, state: AppState = Depends(get_state)):
        t0 = time.perf_counter()
        rec = state.rec
        uidx = rec.lookup_user(req.user_id) if req.user_id is not None else None
        seed_iidx = [rec.movie_index[m] for m in req.liked_movie_ids if m in rec.movie_index]

        uver = await state.cache.get(f"uver:{req.user_id}") if req.user_id is not None else None
        seed_hash = hashlib.md5(",".join(map(str, sorted(seed_iidx))).encode()).hexdigest()[:12] if seed_iidx else "-"
        key = f"recs:{CACHE_VERSION}:{req.user_id}:{uver or 0}:{req.top_k}:{int(req.explain)}:{seed_hash}"

        raw = await state.cache.get(key)
        if raw is not None:
            # Fast path: splice the cached JSON straight into the response (no parse / validate / re-dump).
            latency = (time.perf_counter() - t0) * 1000
            state.stats.record(latency, True)
            return Response(content=f'{raw[:-1]},"cached":true,"latency_ms":{latency:.3f}}}',
                            media_type="application/json")
        body = await single_flight(state, key, lambda: compute(state, req, uidx, seed_iidx))
        degraded = req.explain and state.explainer.llm_enabled and body["explanation_source"] in ("template", "mixed")
        await state.cache.set_json(key, body, DEGRADED_CACHE_TTL_SECONDS if degraded else CACHE_TTL_SECONDS)
        latency = (time.perf_counter() - t0) * 1000
        state.stats.record(latency, False)
        return RecommendationResponse(**body, cached=False, latency_ms=round(latency, 3))

    @app.post("/feedback", response_model=FeedbackResponse)
    async def feedback(req: FeedbackRequest, state: AppState = Depends(get_state)):
        if req.movie_id not in state.rec.movie_index:
            raise HTTPException(404, f"unknown movie_id {req.movie_id}")
        await state.cache.log_feedback({"user_id": req.user_id, "movie_id": req.movie_id,
                                        "feedback": req.feedback, "ts": int(time.time())})
        await state.cache.incr(f"uver:{req.user_id}")  # invalidates this user's cached recommendations
        return FeedbackResponse(status="logged", backend=state.cache.name)

    @app.get("/movies/search", response_model=list[Movie])
    async def search_movies(q: str = Query(..., min_length=1), limit: int = Query(10, ge=1, le=50),
                            state: AppState = Depends(get_state)):
        return state.rec.search_movies(q, limit)

    @app.get("/movies/{movie_id}", response_model=Movie)
    async def get_movie(movie_id: int, state: AppState = Depends(get_state)):
        if movie_id not in state.rec.movie_index:
            raise HTTPException(404, f"unknown movie_id {movie_id}")
        return state.rec.movie(state.rec.movie_index[movie_id])

    @app.get("/users/{user_id}/history", response_model=list[HistoryItem])
    async def user_history(user_id: int, limit: int = Query(20, ge=1, le=200), state: AppState = Depends(get_state)):
        uidx = state.rec.lookup_user(user_id)
        if uidx is None:
            raise HTTPException(404, f"unknown user_id {user_id}")
        items = state.rec.history.items(uidx)[-limit:][::-1]
        ratings = state.rec.history.user_ratings(uidx)[-limit:][::-1]
        return [{**state.rec.movie(int(i)), "rating": float(r)} for i, r in zip(items, ratings)]

    @app.get("/metrics")
    async def metrics(state: AppState = Depends(get_state)):
        return {"offline": load_json(SERVING_DIR / "metrics.json", {}), "live": state.stats.snapshot(),
                "explainer": state.explainer.stats, "cache_backend": state.cache.name}

    return app


app = create_app()
