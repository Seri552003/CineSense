"""Prompt templates for the LLM explanation layer (Week 6)."""

from __future__ import annotations

import json

SYSTEM_PROMPT = """You are CineSense, a movie recommendation assistant.
You explain why each movie was recommended to a specific viewer.
Rules:
- Use ONLY the evidence provided (the viewer's rated movies, shared directors, cast, genres, signals). Never invent facts, plot details, awards or people.
- One sentence per movie, at most 30 words, second person ("you").
- Mention at least one concrete anchor movie from the viewer's history when evidence has one.
- Respond with JSON only: {"explanations": [{"movie_id": <int>, "text": "<sentence>"}]}"""


def build_user_prompt(user_summary: dict, evidence: list[dict]) -> str:
    return (
        "Viewer profile:\n" + json.dumps(user_summary, ensure_ascii=False) +
        "\n\nRecommended movies with retrieved evidence:\n" + json.dumps(evidence, ensure_ascii=False) +
        "\n\nWrite one explanation per recommended movie, in the same order."
    )


def template_explanation(ev: dict) -> str:
    """Deterministic, evidence-grounded fallback used when the LLM is unavailable or slow."""
    title = ev["title"]
    anchors = ev.get("because_you_liked", [])
    if anchors:
        a = anchors[0]
        reasons = []
        if a.get("shared_director"):
            reasons.append(f"director {a['shared_director']}")
        if a.get("shared_cast"):
            reasons.append("cast member " + a["shared_cast"][0])
        if a.get("shared_genres"):
            reasons.append(" & ".join(a["shared_genres"][:2]).lower() + " tone")
        why = ", ".join(reasons[:2]) if reasons else "a similar style and audience"
        return f"Because you rated {a['title']} {a['your_rating']:g}★ — {title} shares its {why}."
    genres = ", ".join(ev.get("genres", [])[:2]).lower() or "crowd-pleasing"
    return f"A highly rated {genres} pick ({ev.get('avg_rating', 0):.1f}★ average) that viewers with your taste enjoy."
