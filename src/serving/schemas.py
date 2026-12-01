"""Pydantic request/response models for the CineSense API (Week 7)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class RecommendationRequest(BaseModel):
    user_id: int | None = Field(None, description="MovieLens userId; unknown ids get popular/seeded results")
    liked_movie_ids: list[int] = Field(default_factory=list, max_length=50,
                                       description="Optional seed movieIds (cold-start users or session likes)")
    top_k: int = Field(10, ge=1, le=50)
    explain: bool = True

    @model_validator(mode="after")
    def _need_user_or_seeds(self):
        if self.user_id is None and not self.liked_movie_ids:
            raise ValueError("provide user_id and/or liked_movie_ids")
        return self


class Movie(BaseModel):
    movie_id: int
    title: str
    year: int | None = None
    genres: list[str] = []
    director: str | None = None
    cast: list[str] = []
    overview: str = ""
    poster_url: str | None = None


class RecommendedMovie(Movie):
    rank: int
    score: float
    explanation: str | None = None
    signals: dict[str, float] = {}


class RecommendationResponse(BaseModel):
    user_id: int | None
    strategy: Literal["hybrid", "seeded", "popular"]
    recommendations: list[RecommendedMovie]
    explanation_source: Literal["llm", "template", "cache", "mixed", "none"]
    cached: bool = False
    latency_ms: float = 0.0


class FeedbackRequest(BaseModel):
    user_id: int
    movie_id: int
    feedback: Literal["like", "dislike", "watched", "skip"]


class FeedbackResponse(BaseModel):
    status: Literal["logged"]
    backend: str


class HistoryItem(Movie):
    rating: float


class HealthResponse(BaseModel):
    status: str
    cache_backend: str
    n_items: int
    n_users: int
    llm_enabled: bool
    ranker_loaded: bool
