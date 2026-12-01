"""
Final neural re-ranker (Week 5).

For users with validation positives, the train-only pipeline (two-tower user
vectors from train history + FAISS) proposes 200 candidates; each candidate
gets the features in ``src.recommender.FEATURE_NAMES`` (two-tower score,
LightGCN score, multimodal content similarity, genre affinity, popularity,
quality, retrieval rank, cold flag, history length). A small MLP is trained
with a listwise softmax loss to put the validation positives on top.

Weights are exported to ``artifacts/serving/ranker.npz`` and run in numpy at
serving time.

Usage:
    python -m src.models.ranker
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn

from src.config import (FAISS_TOP_K, POSITIVE_RATING, RANDOM_SEED, RANKER_EPOCHS, RANKER_HIDDEN, RANKER_TRAIN_USERS,
                        REPORTS_DIR, SERVING_DIR)
from src.data.loaders import load_dataset
from src.evaluation.metrics import ndcg_at_k
from src.recommender import FEATURE_NAMES, HybridRecommender, Ranker, _zscore
from src.utils import get_logger, save_json, set_seed

logger = get_logger(__name__)


def build_lists(rec: HybridRecommender, targets: dict[int, set], max_users: int, seed: int = RANDOM_SEED):
    rng = np.random.default_rng(seed)
    users = np.array(sorted(targets))
    users = rng.choice(users, size=min(max_users, len(users)), replace=False)
    xs, ys = [], []
    for u in users:
        prof = rec.profile(int(u))
        cand, s = rec.retrieve(prof, FAISS_TOP_K)
        if not len(cand):
            continue
        y = np.isin(cand, list(targets[u])).astype(np.float32)
        if y.sum() == 0:
            continue
        xs.append(rec.features(prof, cand, s))
        ys.append(y)
    logger.info("Ranker lists: %d/%d users have a positive among %d candidates", len(xs), len(users), FAISS_TOP_K)
    return xs, ys


def pad(xs, ys):
    n = max(len(x) for x in xs)
    X = np.zeros((len(xs), n, xs[0].shape[1]), np.float32)
    Y = np.zeros((len(xs), n), np.float32)
    M = np.zeros((len(xs), n), bool)
    for j, (x, y) in enumerate(zip(xs, ys)):
        X[j, : len(x)], Y[j, : len(y)], M[j, : len(x)] = x, y, True
    return torch.as_tensor(X), torch.as_tensor(Y), torch.as_tensor(M)


class RankerMLP(nn.Module):
    def __init__(self, n_features: int, hidden=RANKER_HIDDEN):
        super().__init__()
        layers, d = [], n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def export(self, mean: np.ndarray, std: np.ndarray) -> Ranker:
        lin = [m for m in self.net if isinstance(m, nn.Linear)]
        return Ranker([(l.weight.detach().numpy().T.copy(), l.bias.detach().numpy().copy()) for l in lin], mean, std)


def listwise_loss(scores, labels, mask):
    scores = scores.masked_fill(~mask, -1e9)
    target = labels / labels.sum(1, keepdim=True).clamp(min=1)
    return -(target * torch.log_softmax(scores, dim=1)).sum(1).mean()


def mean_ndcg(score_fn, xs, ys, k: int = 10) -> float:
    vals = []
    for x, y in zip(xs, ys):
        order = np.argsort(-score_fn(x))
        vals.append(ndcg_at_k(order.tolist(), set(np.where(y > 0)[0].tolist()), k))
    return float(np.mean(vals)) if vals else 0.0


def train(epochs: int = RANKER_EPOCHS, max_users: int = RANKER_TRAIN_USERS, seed: int = RANDOM_SEED) -> Ranker:
    set_seed(seed)
    ds = load_dataset(with_test=False)
    val_pos = ds.val[ds.val["rating"] >= POSITIVE_RATING]
    targets = val_pos.groupby("uidx")["iidx"].apply(set).to_dict()
    rec = HybridRecommender.load(variant="fit")
    xs, ys = build_lists(rec, targets, max_users, seed)
    if len(xs) < 10:
        raise RuntimeError("Too few validation lists with positives to train the ranker")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(xs))
    n_hold = max(1, len(xs) // 10)
    hold, fit = order[:n_hold], order[n_hold:]
    stacked = np.concatenate([xs[j] for j in fit])
    mean, std = stacked.mean(0), stacked.std(0) + 1e-6

    X, Y, M = pad([(xs[j] - mean) / std for j in fit], [ys[j] for j in fit])
    model = RankerMLP(len(FEATURE_NAMES))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    batch = 256
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        total = 0.0
        for s in range(0, len(X), batch):
            b = perm[s:s + batch]
            loss = listwise_loss(model(X[b]), Y[b], M[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            logger.info("[ranker] epoch %d  listwise_loss=%.4f", epoch + 1, total / len(X))

    ranker = model.eval().export(mean.astype(np.float32), std.astype(np.float32))
    ranker.save(SERVING_DIR / "ranker.npz")

    hx, hy = [xs[j] for j in hold], [ys[j] for j in hold]
    report = {
        "n_lists": len(xs), "holdout_lists": len(hx),
        "holdout_ndcg@10": {
            "two_tower": mean_ndcg(lambda x: x[:, 0], hx, hy),
            "two_tower+lightgcn": mean_ndcg(lambda x: _zscore(x[:, 0]) + _zscore(x[:, 1]), hx, hy),
            "ranker": mean_ndcg(ranker, hx, hy),
        },
    }
    save_json(report, REPORTS_DIR / "ranker.json")
    logger.info("Ranker hold-out NDCG@10 (within candidates): %s", report["holdout_ndcg@10"])
    return ranker


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=RANKER_EPOCHS)
    p.add_argument("--max-users", type=int, default=RANKER_TRAIN_USERS)
    a = p.parse_args()
    train(a.epochs, a.max_users)
