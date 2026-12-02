"""End-to-end model tests on the tiny synthetic pipeline (see conftest.pipeline)."""

import numpy as np
import pandas as pd
import pytest

from src.utils import load_json


def test_artifacts_and_shapes(pipeline):
    s = pipeline.SERVING_DIR
    items = pd.read_parquet(s / "items.parquet")
    n_items = len(items)
    assert np.load(s / "item_tt.npy").shape == (n_items, pipeline.TWO_TOWER_EMBED_DIM)
    assert np.load(s / "item_gcn.npy").shape == (n_items, pipeline.LIGHTGCN_EMBED_DIM)
    assert np.load(s / "content.npy").shape == (n_items, pipeline.CONTENT_DIM)
    np.testing.assert_allclose(np.linalg.norm(np.load(s / "item_tt.npy"), axis=1), 1.0, atol=1e-4)
    assert (s / "ranker.npz").exists() and (pipeline.INDEX_DIR / "items_hnsw.index").exists()


def test_never_rated_items_get_content_embeddings(pipeline):
    """Cold-start: movies with zero training ratings still get distinct, non-degenerate two-tower vectors."""
    s = pipeline.SERVING_DIR
    count = np.load(s / "item_count.npy")
    emb = np.load(s / "item_tt.npy")
    cold = np.where(count == 0)[0]
    assert len(cold) > 10
    sims = emb[cold[:50]] @ emb[cold[:50]].T
    assert np.isfinite(emb[cold]).all()
    assert sims[np.triu_indices(len(sims), 1)].mean() < 0.99  # not all collapsed to one vector


def test_recommendations_exclude_seen_and_are_sorted(pipeline):
    from src.recommender import HybridRecommender

    rec = HybridRecommender.load()
    for u in range(5):
        recs, prof = rec.recommend(u, k=10)
        ids = [r.iidx for r in recs]
        assert len(ids) == 10 and len(set(ids)) == 10
        assert not set(ids) & set(prof.hist_items.tolist())
        scores = [r.score for r in recs]
        assert scores == sorted(scores, reverse=True)


def test_seeded_cold_user(pipeline):
    from src.recommender import HybridRecommender

    rec = HybridRecommender.load()
    recs, prof = rec.recommend(None, seed_items=[0, 1, 2], k=5)
    assert len(recs) == 5 and not {0, 1, 2} & {r.iidx for r in recs}


def test_reports_written(pipeline):
    r = pipeline.REPORTS_DIR
    off = load_json(r / "offline_eval.json")
    assert set(off["models"]) >= {"content_baseline", "two_tower", "cinesense_hybrid"}
    for res in off["models"].values():
        assert 0.0 <= res["ndcg@10"] <= 1.0
    cold = load_json(r / "cold_start.json")
    assert cold["cf"]["rmse_cold"] > 0 and cold["hybrid"]["rmse_cold"] > 0
    lat = load_json(r / "latency.json")
    assert lat["hnsw"]["recall@10"] > 0.9
    assert (r / "evaluation_report.md").read_text().startswith("# CineSense evaluation report")


def test_hybrid_beats_content_baseline_on_synthetic(pipeline):
    off = load_json(pipeline.REPORTS_DIR / "offline_eval.json")["models"]
    assert off["cinesense_hybrid"]["ndcg@10"] > off["content_baseline"]["ndcg@10"]
    assert off["cinesense_hybrid"]["ndcg@10"] > off["popularity"]["ndcg@10"]


def test_in_batch_softmax_masks_duplicates():
    torch = pytest.importorskip("torch")
    from src.models.two_tower import in_batch_softmax_loss

    u = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    items = torch.tensor([0, 1, 1, 2])
    loss = in_batch_softmax_loss(u, u.clone(), items, torch.zeros(3), 0.1)
    assert torch.isfinite(loss)
