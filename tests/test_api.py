"""Tests for the FastAPI service (src/serving/main.py) and the LLM explainer."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def rec(pipeline):
    from src.recommender import HybridRecommender

    return HybridRecommender.load()


@pytest.fixture()
def client(rec, tmp_path):
    from src.serving.cache import Cache, MemoryBackend
    from src.serving.main import create_app

    cache = Cache(MemoryBackend(feedback_path=tmp_path / "feedback.jsonl"))
    with TestClient(create_app(rec=rec, cache=cache)) as c:
        c.feedback_path = tmp_path / "feedback.jsonl"
        yield c


def _known_user(rec):
    return next(iter(rec.user_index))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["ranker_loaded"] and body["cache_backend"] == "memory"


def test_recommendations_known_user_and_cache(client, rec):
    uid = _known_user(rec)
    r = client.post("/recommendations", json={"user_id": uid, "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["strategy"] == "hybrid" and len(body["recommendations"]) == 5 and not body["cached"]
    assert body["explanation_source"] == "template"
    assert all(m["explanation"] for m in body["recommendations"])
    assert [m["rank"] for m in body["recommendations"]] == [1, 2, 3, 4, 5]
    seen = {rec.movie(int(i))["movie_id"] for i in rec.history.items(rec.lookup_user(uid))}
    assert not seen & {m["movie_id"] for m in body["recommendations"]}

    again = client.post("/recommendations", json={"user_id": uid, "top_k": 5}).json()
    assert again["cached"] and again["recommendations"] == body["recommendations"]


def test_feedback_logs_and_invalidates_cache(client, rec):
    uid = _known_user(rec)
    first = client.post("/recommendations", json={"user_id": uid, "top_k": 3}).json()
    movie = first["recommendations"][0]["movie_id"]
    r = client.post("/feedback", json={"user_id": uid, "movie_id": movie, "feedback": "like"})
    assert r.status_code == 200 and r.json()["status"] == "logged"
    logged = [json.loads(line) for line in client.feedback_path.read_text().splitlines()]
    assert logged[-1]["movie_id"] == movie and logged[-1]["feedback"] == "like"
    assert not client.post("/recommendations", json={"user_id": uid, "top_k": 3}).json()["cached"]
    assert client.post("/feedback", json={"user_id": uid, "movie_id": -1, "feedback": "like"}).status_code == 404


def test_unknown_user_gets_popular_and_seeded_user_gets_personalised(client, rec):
    body = client.post("/recommendations", json={"user_id": 10**9, "top_k": 4, "explain": False}).json()
    assert body["strategy"] == "popular" and len(body["recommendations"]) == 4
    seeds = [rec.movie(i)["movie_id"] for i in range(3)]
    body = client.post("/recommendations", json={"liked_movie_ids": seeds, "top_k": 4}).json()
    assert body["strategy"] == "seeded" and not set(seeds) & {m["movie_id"] for m in body["recommendations"]}


def test_validation_errors(client):
    assert client.post("/recommendations", json={"top_k": 5}).status_code == 422
    assert client.post("/recommendations", json={"user_id": 1, "top_k": 500}).status_code == 422
    assert client.post("/feedback", json={"user_id": 1, "movie_id": 1, "feedback": "meh"}).status_code == 422


def test_search_history_movie_metrics(client, rec):
    title_word = rec.movie(0)["title"].split()[0]
    hits = client.get("/movies/search", params={"q": title_word}).json()
    assert hits and all(title_word.lower() in h["title"].lower() for h in hits)
    mid = rec.movie(0)["movie_id"]
    assert client.get(f"/movies/{mid}").json()["movie_id"] == mid
    hist = client.get(f"/users/{_known_user(rec)}/history", params={"limit": 5}).json()
    assert 0 < len(hist) <= 5 and "rating" in hist[0]
    client.post("/recommendations", json={"user_id": _known_user(rec), "top_k": 2})
    m = client.get("/metrics").json()
    assert m["live"]["requests"] >= 1 and "ndcg@10" in m["offline"]


def test_concurrent_requests_are_coalesced(rec, tmp_path):
    """Many simultaneous identical requests -> one computation (single-flight), all succeed."""
    from src.serving.cache import Cache, MemoryBackend
    from src.serving.main import create_app

    app = create_app(rec=rec, cache=Cache(MemoryBackend(feedback_path=tmp_path / "f.jsonl")))
    uid = _known_user(rec)

    async def go():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                rs = await asyncio.gather(*[c.post("/recommendations", json={"user_id": uid, "top_k": 5})
                                            for _ in range(200)])
            return rs, app.state.cinesense.explainer.stats

    responses, stats = asyncio.run(go())
    assert all(r.status_code == 200 for r in responses)
    assert len({json.dumps(r.json()["recommendations"]) for r in responses}) == 1
    assert stats["template"] == 1  # explanation built once for 200 concurrent requests


# --------------------------------------------------------------------------- LLM explainer
def _explainer(rec, handler):
    from src.explain.llm_explainer import Explainer

    return Explainer(rec, api_key="test-key", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_llm_explanations_grounded_and_parsed(rec):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        captured["payload"] = payload
        evidence = json.loads(payload["messages"][1]["content"].split("evidence:\n", 1)[1].split("\n\nWrite", 1)[0])
        content = {"explanations": [{"movie_id": e["movie_id"], "text": f"LLM says {e['title']}"} for e in evidence]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})

    exp = _explainer(rec, handler)
    recs, prof = rec.recommend(0, k=3)
    out, source = asyncio.run(exp.explain(prof, recs))
    assert source == "llm" and len(out) == 3 and all(v.startswith("LLM says") for v in out.values())
    p = captured["payload"]
    assert p["model"] == "openai/gpt-oss-20b" and p["reasoning_effort"] == "low" and p["response_format"] == {"type": "json_object"}
    assert "because_you_liked" in p["messages"][1]["content"]  # RAG evidence is in the prompt


def test_llm_failure_falls_back_to_template(rec):
    exp = _explainer(rec, lambda request: httpx.Response(429, json={"error": "rate limited"}))
    recs, prof = rec.recommend(0, k=3)
    out, source = asyncio.run(exp.explain(prof, recs))
    assert source == "template" and len(out) == 3 and all(out.values())
    assert exp.stats["llm_failures"] == 1


def test_rate_limit_opens_cooldown_and_sheds(rec):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, headers={"retry-after": "30"}, json={"error": "rate limited"})

    exp = _explainer(rec, handler)
    recs, prof = rec.recommend(0, k=3)

    async def go():
        first = await exp.explain(prof, recs)
        second = await exp.explain(prof, recs)  # inside the cool-down: no LLM call
        return first, second

    (_, s1), (out2, s2) = asyncio.run(go())
    assert s1 == s2 == "template" and all(out2.values())
    assert calls["n"] == 1 and exp.stats["shed"] == 1


def test_saturated_llm_sheds_instead_of_queueing(rec):
    exp = _explainer(rec, lambda request: httpx.Response(500))
    recs, prof = rec.recommend(0, k=3)

    async def go():
        for _ in range(exp._sem._value):  # occupy every LLM slot
            await exp._sem.acquire()
        return await asyncio.wait_for(exp.explain(prof, recs), timeout=1)

    out, source = asyncio.run(go())
    assert source == "template" and all(out.values()) and exp.stats["shed"] == 1
    assert exp.stats["llm_calls"] == 0


def test_unknown_model_pauses_llm_after_one_call(rec):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    exp = _explainer(rec, handler)
    recs, prof = rec.recommend(0, k=3)

    async def go():
        return [await exp.explain(prof, recs) for _ in range(5)]

    results = asyncio.run(go())
    assert all(src == "template" and all(out.values()) for out, src in results)
    assert calls["n"] == 1 and exp.stats["shed"] == 4
