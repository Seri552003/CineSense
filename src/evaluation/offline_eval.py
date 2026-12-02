"""
Offline ranking evaluation on the chronological test split (Week 7).

For a sample of test users (default 10K), each model ranks every unseen movie
(train + val history excluded) and is scored against the user's held-out test
positives (rating >= 4):

* popularity            - most-rated movies
* content_baseline      - brute-force cosine on fused SBERT+CLIP vectors
* two_tower             - FAISS HNSW retrieval only
* two_tower+lightgcn    - retrieval re-ranked with LightGCN (z-score blend)
* cinesense_hybrid      - retrieval + LightGCN + neural ranker (what the API serves)

Writes ``artifacts/reports/offline_eval.json``.

Usage:
    python -m src.evaluation.offline_eval [--max-users 10000]
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import EVAL_K_VALUES, EVAL_MAX_USERS, POSITIVE_RATING, PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR
from src.evaluation.metrics import catalog_coverage, intra_list_diversity, ranking_metrics
from src.models import content_based_baseline as cbb
from src.recommender import HybridRecommender
from src.utils import get_logger, save_json

logger = get_logger(__name__)
MODELS = ["popularity", "content_baseline", "two_tower", "two_tower+lightgcn", "cinesense_hybrid"]
_MODE = {"two_tower": "two_tower", "two_tower+lightgcn": "tt_gcn", "cinesense_hybrid": "hybrid"}


def evaluate(rec: HybridRecommender, test: pd.DataFrame, max_users: int = EVAL_MAX_USERS,
             seed: int = RANDOM_SEED, ks=EVAL_K_VALUES) -> dict:
    pos = test[test["rating"] >= POSITIVE_RATING]
    targets = pos.groupby("uidx")["iidx"].apply(set)
    users = targets.index.to_numpy()
    rng = np.random.default_rng(seed)
    users = rng.choice(users, size=min(max_users, len(users)), replace=False)
    k_max = max(ks)

    per_model = {m: defaultdict(list) for m in MODELS}
    lists = {m: [] for m in MODELS}
    for u in tqdm(users, desc="evaluating"):
        u = int(u)
        rel = targets[u]
        prof = rec.profile(u)
        seen = prof.hist_items
        ranked = {
            "popularity": cbb.recommend_popular(rec.item_count, seen, k_max).tolist(),
            "content_baseline": cbb.recommend(prof.content_vec, rec.content, seen, k_max).tolist(),
        }
        cand, s = rec.retrieve(prof)
        for name, mode in _MODE.items():
            ranked[name] = [r.iidx for r in rec.rank(prof, cand, s, k_max, mode)]
        for name, r in ranked.items():
            for metric, v in ranking_metrics(r, rel, ks).items():
                per_model[name][metric].append(v)
            lists[name].append(r[:10])

    results = {}
    for name in MODELS:
        res = {metric: float(np.mean(v)) for metric, v in per_model[name].items()}
        res["coverage@10"] = catalog_coverage(lists[name], rec.n_items)
        res["diversity@10"] = intra_list_diversity(lists[name], np.asarray(rec.content))
        results[name] = res
    base, best = results["content_baseline"]["ndcg@10"], results["cinesense_hybrid"]["ndcg@10"]
    return {"n_users": int(len(users)), "relevance": f"test rating >= {POSITIVE_RATING}", "models": results,
            "ndcg@10_lift_vs_content": (best - base) / base if base > 0 else None}


def main(max_users: int = EVAL_MAX_USERS) -> dict:
    rec = HybridRecommender.load()
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    report = evaluate(rec, test, max_users)
    save_json(report, REPORTS_DIR / "offline_eval.json")
    for name, res in report["models"].items():
        logger.info("%-20s NDCG@10=%.4f  Recall@10=%.4f  HR@10=%.4f  cov=%.3f", name, res["ndcg@10"],
                    res["recall@10"], res["hit@10"], res["coverage@10"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--max-users", type=int, default=EVAL_MAX_USERS)
    main(p.parse_args().max_users)
