"""
Biased matrix factorisation for explicit ratings, collaborative-only vs. multimodal (Week 2-3).

* ``cf``     : r_hat = mu + b_u + b_i + p_u . q_i           (classic Koren-style MF)
* ``hybrid`` : q_i  = q_id_i + W c_i,  b_i = b_id_i + w . c_i
               where c_i is the fused SBERT + CLIP + genre vector. During training
               the ID part is dropped for a random 25% of samples, and for items
               with no training ratings only the content part exists - so the model
               learns to predict ratings for cold-start movies from content alone.

Running this module trains both variants and writes the cold-start RMSE
comparison (test ratings on items with < 10 training ratings) to
``artifacts/reports/cold_start.json``.

Usage:
    python -m src.models.matrix_factorization
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn

from src.config import (COLD_START_THRESHOLD, EMBEDDING_DIR, MF_BATCH_SIZE, MF_EMBED_DIM, MF_EPOCHS, MF_LR,
                        MF_CONVEX_BLEND, MF_REG, MF_SHRINK_K, MODEL_DIR, RANDOM_SEED, REPORTS_DIR)
from src.data.loaders import item_statistics, load_dataset
from src.evaluation.metrics import mae, rmse
from src.utils import get_logger, save_json, set_seed

logger = get_logger(__name__)


class BiasedMF(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = MF_EMBED_DIM, global_mean: float = 3.5,
                 content: np.ndarray | None = None, id_dropout: float = 0.25, shrink_k: float = 0.0,
                 convex: bool = False):
        super().__init__()
        self.mu = global_mean
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        for e in (self.user_emb, self.item_emb):
            nn.init.normal_(e.weight, std=0.01)
        for e in (self.user_bias, self.item_bias):
            nn.init.zeros_(e.weight)
        self.hybrid = content is not None
        self.id_dropout = id_dropout
        if self.hybrid:
            self.register_buffer("content", torch.as_tensor(content, dtype=torch.float32))
            self.content_proj = nn.Sequential(nn.Linear(content.shape[1], 128), nn.ReLU(), nn.Linear(128, dim))
            self.content_bias = nn.Linear(content.shape[1], 1)
        # items seen during training; unseen items fall back to content (hybrid) or biases (cf)
        self.register_buffer("warm", torch.zeros(n_items, dtype=torch.bool))
        # train-rating count per item: the hybrid weights an item's own ID factors by n / (n + k),
        # so rarely-rated movies lean on their multimodal content and popular ones on their history
        self.register_buffer("item_count", torch.zeros(n_items, dtype=torch.float32))
        self.shrink_k = shrink_k
        self.convex = convex  # blend ID and content (weights a, 1-a) instead of adding content on top

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.user_emb(u)
        q_id, b_id = self.item_emb(i), self.item_bias(i).squeeze(-1)
        use_id = self.warm[i].float()
        if self.hybrid and self.shrink_k > 0:
            n = self.item_count[i]
            use_id = use_id * n / (n + self.shrink_k)
        if self.hybrid and self.training:
            use_id = use_id * (torch.rand_like(use_id) > self.id_dropout).float()
        q, b_i = q_id * use_id[:, None], b_id * use_id
        if self.hybrid:
            c = self.content[i]
            w_c = (1.0 - use_id) if self.convex else torch.ones_like(use_id)
            q = q + w_c[:, None] * self.content_proj(c)
            b_i = b_i + w_c * self.content_bias(c).squeeze(-1)
        pred = self.mu + self.user_bias(u).squeeze(-1) + b_i + (p * q).sum(-1)
        reg = (p.pow(2).sum(-1) + q_id.pow(2).sum(-1) + b_id.pow(2)).mean()
        return pred, reg

    @torch.no_grad()
    def predict(self, u: np.ndarray, i: np.ndarray, batch: int = 65536) -> np.ndarray:
        self.eval()
        out = []
        for s in range(0, len(u), batch):
            pred, _ = self(torch.as_tensor(u[s:s + batch]), torch.as_tensor(i[s:s + batch]))
            out.append(pred.clamp(0.5, 5.0).numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def train_mf(train, val, n_users: int, n_items: int, content: np.ndarray | None = None,
             epochs: int = MF_EPOCHS, batch_size: int = MF_BATCH_SIZE, lr: float = MF_LR,
             reg: float = MF_REG, seed: int = RANDOM_SEED, shrink_k: float = 0.0,
             id_dropout: float = 0.25, convex: bool = False) -> BiasedMF:
    set_seed(seed)
    u = torch.as_tensor(train["uidx"].to_numpy(np.int64))
    i = torch.as_tensor(train["iidx"].to_numpy(np.int64))
    r = torch.as_tensor(train["rating"].to_numpy(np.float32))
    model = BiasedMF(n_users, n_items, global_mean=float(r.mean()), content=content,
                     id_dropout=id_dropout, shrink_k=shrink_k, convex=convex)
    model.warm[i.unique()] = True
    model.item_count += torch.bincount(i, minlength=n_items).float()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    name = "hybrid" if content is not None else "cf"

    best, best_state, patience = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(u))
        total = 0.0
        for s in range(0, len(u), batch_size):
            b = perm[s:s + batch_size]
            pred, l2 = model(u[b], i[b])
            loss = nn.functional.mse_loss(pred, r[b]) + reg * l2
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        val_rmse = rmse(val["rating"].to_numpy(), model.predict(val["uidx"].to_numpy(np.int64), val["iidx"].to_numpy(np.int64)))
        logger.info("[MF-%s] epoch %d  train_loss=%.4f  val_rmse=%.4f", name, epoch + 1, total / len(u), val_rmse)
        if val_rmse < best - 1e-4:
            best, best_state, patience = val_rmse, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 2:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def cold_start_report(models: dict[str, BiasedMF], test, train_counts: np.ndarray,
                      threshold: int = COLD_START_THRESHOLD) -> dict:
    u, i, r = test["uidx"].to_numpy(np.int64), test["iidx"].to_numpy(np.int64), test["rating"].to_numpy()
    cold = train_counts[i] < threshold
    unseen = train_counts[i] == 0
    report = {"threshold": threshold, "n_test": int(len(r)), "n_cold": int(cold.sum()), "n_unseen": int(unseen.sum())}
    for name, m in models.items():
        pred = m.predict(u, i)
        report[name] = {
            "rmse_all": rmse(r, pred), "mae_all": mae(r, pred),
            "rmse_cold": rmse(r[cold], pred[cold]) if cold.any() else None,
            "rmse_unseen": rmse(r[unseen], pred[unseen]) if unseen.any() else None,
        }
    if "cf" in report and "hybrid" in report and report["cf"]["rmse_cold"]:
        report["cold_rmse_reduction"] = 1 - report["hybrid"]["rmse_cold"] / report["cf"]["rmse_cold"]
    return report


def main(epochs: int = MF_EPOCHS) -> dict:
    ds = load_dataset()
    content = np.load(EMBEDDING_DIR / "content.npy")
    train_counts, _ = item_statistics(ds.train, ds.n_items)

    cf = train_mf(ds.train, ds.val, ds.n_users, ds.n_items, content=None, epochs=epochs)
    hybrid = train_mf(ds.train, ds.val, ds.n_users, ds.n_items, content=content, epochs=epochs,
                      shrink_k=MF_SHRINK_K, convex=MF_CONVEX_BLEND)
    torch.save(cf.state_dict(), MODEL_DIR / "mf_cf.pt")
    torch.save(hybrid.state_dict(), MODEL_DIR / "mf_hybrid.pt")

    report = cold_start_report({"cf": cf, "hybrid": hybrid}, ds.test, train_counts)
    save_json(report, REPORTS_DIR / "cold_start.json")
    logger.info("Cold-start RMSE (items < %d train ratings): CF=%.4f  multimodal=%.4f  (%.1f%% lower)",
                COLD_START_THRESHOLD, report["cf"]["rmse_cold"] or float("nan"),
                report["hybrid"]["rmse_cold"] or float("nan"), 100 * report.get("cold_rmse_reduction", float("nan")))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=MF_EPOCHS)
    main(p.parse_args().epochs)
