"""
RAG-style LLM explanations for recommendations (Week 6).

Retrieval: for every recommended movie we retrieve grounding evidence from
the user's own history - the liked movies closest to it in the multimodal
content space, plus the directors / cast / genres they share - together with
the ranking signals (collaborative, graph, content scores).

Generation: one batched call per request to an open-weight LLM on Groq's
OpenAI-compatible endpoint (default gpt-oss-20b; LLM_MODEL_NAME picks any Groq chat model, e.g. Llama), in JSON mode, bounded by a concurrency semaphore
and a timeout. Any failure (no key, timeout, bad JSON, rate limit) falls back
to the deterministic template. Under load the explainer sheds instead of
queueing: if every LLM slot is busy, or the provider rate-limited us recently
(HTTP 429 opens a short cool-down), the request gets the template straight
away, so a slow or throttled LLM can never stall the API. A configuration
error (401/403/404: bad key or unknown model) pauses the LLM for longer and is
logged once, instead of failing on every request.
LLM explanations are cached in Redis per (user, movie).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import httpx
import numpy as np

from src.config import (GROQ_API_KEY, GROQ_API_URL, LLM_MAX_CONCURRENCY, LLM_MAX_TOKENS, LLM_MODEL_NAME,
                        LLM_TIMEOUT_SECONDS)
from src.explain.prompt_templates import SYSTEM_PROMPT, build_user_prompt, template_explanation
from src.recommender import HybridRecommender, Recommendation, UserProfile
from src.utils import get_logger

logger = get_logger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs every request at INFO

CONFIG_ERROR_COOLDOWN_SECONDS = 300


class Explainer:
    def __init__(self, rec: HybridRecommender, api_key: str = GROQ_API_KEY, model: str = LLM_MODEL_NAME,
                 url: str = GROQ_API_URL, timeout: float = LLM_TIMEOUT_SECONDS,
                 max_concurrency: int = LLM_MAX_CONCURRENCY, client: httpx.AsyncClient | None = None):
        self.rec, self.api_key, self.model, self.url, self.timeout = rec, api_key, model, url, timeout
        self._sem = asyncio.Semaphore(max_concurrency)
        self._client = client
        self.stats = {"llm_calls": 0, "llm_failures": 0, "template": 0, "shed": 0}
        self._cooldown_until = 0.0  # monotonic time until which we skip the LLM after a 429

    @property
    def llm_enabled(self) -> bool:
        return bool(self.api_key)

    def _saturated(self) -> bool:
        return self._sem.locked() or time.monotonic() < self._cooldown_until

    def _rate_limited(self, resp: httpx.Response) -> None:
        try:
            wait = float(resp.headers.get("retry-after", 10))
        except ValueError:
            wait = 10.0
        self._cooldown_until = time.monotonic() + min(max(wait, 1.0), 60.0)

    def _config_error(self, resp: httpx.Response) -> None:
        in_cooldown = time.monotonic() < self._cooldown_until
        self._cooldown_until = time.monotonic() + CONFIG_ERROR_COOLDOWN_SECONDS
        if not in_cooldown:
            logger.error("LLM returned HTTP %d (check GROQ_API_KEY and LLM_MODEL_NAME=%r): %s - using templates "
                         "for the next %d s", resp.status_code, self.model, resp.text[:200],
                         CONFIG_ERROR_COOLDOWN_SECONDS)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    def _client_or_new(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout, limits=httpx.Limits(max_connections=LLM_MAX_CONCURRENCY * 2))
        return self._client

    # ------------------------------------------------------------- retrieval
    def evidence(self, profile: UserProfile, recs: list[Recommendation], n_anchors: int = 2) -> list[dict]:
        liked = profile.liked
        ratings = dict(zip(profile.hist_items.tolist(), profile.hist_ratings.tolist()))
        liked_vecs = np.asarray(self.rec.content[liked]) if len(liked) else None
        out = []
        for r in recs:
            m = self.rec.movie(r.iidx)
            ev = {"movie_id": m["movie_id"], "title": m["title"], "genres": m["genres"], "director": m["director"],
                  "cast": m["cast"][:3], "avg_rating": round(float(self.rec.item_mean[r.iidx]), 2),
                  "signals": {k: round(v, 3) for k, v in r.signals.items()
                              if k in ("tt_score", "gcn_score", "content_sim", "genre_affinity")},
                  "because_you_liked": []}
            if liked_vecs is not None:
                sims = liked_vecs @ np.asarray(self.rec.content[r.iidx])
                for j in np.argsort(-sims)[:n_anchors]:
                    a = self.rec.movie(int(liked[j]))
                    ev["because_you_liked"].append({
                        "title": a["title"], "your_rating": ratings.get(int(liked[j]), 5.0),
                        "similarity": round(float(sims[j]), 3),
                        "shared_genres": [g for g in m["genres"] if g in a["genres"]],
                        "shared_director": m["director"] if m["director"] and m["director"] == a["director"] else None,
                        "shared_cast": [c for c in m["cast"] if c in a["cast"]],
                    })
            out.append(ev)
        return out

    def user_summary(self, profile: UserProfile) -> dict:
        top = profile.hist_items[np.argsort(-profile.hist_ratings, kind="stable")][:5]
        genre_counts: dict[str, int] = {}
        for i in profile.liked[-50:]:
            for g in self.rec.movie(int(i))["genres"]:
                genre_counts[g] = genre_counts.get(g, 0) + 1
        return {"num_ratings": int(len(profile.hist_items)),
                "favourite_movies": [self.rec.movie(int(i))["title"] for i in top],
                "favourite_genres": sorted(genre_counts, key=genre_counts.get, reverse=True)[:3]}

    # ------------------------------------------------------------ generation
    async def _call_llm(self, profile: UserProfile, evidence: list[dict]) -> dict[int, str]:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": build_user_prompt(self.user_summary(profile), evidence)}],
            "temperature": 0.3,
            "max_tokens": LLM_MAX_TOKENS,
            "response_format": {"type": "json_object"},
        }
        if self.model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"  # reasoning tokens count toward max_tokens
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with self._sem:
            self.stats["llm_calls"] += 1
            resp = await asyncio.wait_for(self._client_or_new().post(self.url, json=payload, headers=headers),
                                          timeout=self.timeout)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return {int(e["movie_id"]): str(e["text"]).strip() for e in parsed.get("explanations", []) if e.get("text")}

    async def explain(self, profile: UserProfile, recs: list[Recommendation]) -> tuple[dict[int, str], str]:
        """Return ({movie_id: explanation}, source) where source is 'llm' or 'template'."""
        evidence = self.evidence(profile, recs)
        fallback = {e["movie_id"]: template_explanation(e) for e in evidence}
        if not self.llm_enabled or not recs:
            self.stats["template"] += 1
            return fallback, "template"
        if self._saturated():
            self.stats["shed"] += 1
            return fallback, "template"
        try:
            generated = await self._call_llm(profile, evidence)
        except httpx.HTTPStatusError as exc:
            self.stats["llm_failures"] += 1
            code = exc.response.status_code
            if code == 429:
                self._rate_limited(exc.response)
            elif code in (401, 403, 404):
                self._config_error(exc.response)
                return fallback, "template"
            logger.warning("LLM explanation failed (HTTP %d) - using template", code)
            return fallback, "template"
        except (httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            self.stats["llm_failures"] += 1
            logger.warning("LLM explanation failed (%s: %s) - using template", type(exc).__name__, exc)
            return fallback, "template"
        return {mid: generated.get(mid) or fallback[mid] for mid in fallback}, "llm"
