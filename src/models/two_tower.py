"""
Two-tower neural retrieval model (Week 5).

Item tower
    [item-ID embedding ; gated fusion(SBERT text, CLIP image, genres)] -> MLP -> 128-d, L2-normalised.
    The gate learns per-item weights over the modalities (the image gate is
    masked out when a movie has no CLIP vector). Item IDs are randomly hidden
    during training (``TWO_TOWER_ID_DROPOUT``) and are always hidden for movies
    with no training interactions, so all 62K movies - including never-rated
    ones - get a usable embedding from content alone.

User tower
    [user-ID embedding ; mean of the user's last 50 positive items] -> MLP -> 128-d.
    The target item is masked out of its own history to avoid leakage.

Training
    In-batch sampled softmax with temperature and logQ popularity correction
    (Yi et al., 2019), on positive (rating >= 4) interactions.

Outputs (``artifacts/serving``):
    item_tt.npy       - item embeddings, indexed by FAISS HNSW
    user_tt.npy       - user embeddings from train+val history (serving / test)
    user_tt_fit.npy   - user embeddings from train history only (ranker training)

Usage:
    python -m src.models.two_tower [--epochs 3]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.config import (EMBEDDING_DIR, MODEL_DIR, POSITIVE_RATING, RANDOM_SEED, SERVING_DIR, TWO_TOWER_BATCH_SIZE,
                        TWO_TOWER_EMBED_DIM, TWO_TOWER_EPOCHS, TWO_TOWER_HIDDEN_DIM, TWO_TOWER_HISTORY_LEN,
                        TWO_TOWER_ID_DROPOUT, TWO_TOWER_LR, TWO_TOWER_TEMPERATURE)
from src.data.loaders import load_dataset
from src.features.multimodal import load_modalities
from src.utils import UserHistory, get_logger, l2_normalize, last_positive_history, set_seed

logger = get_logger(__name__)


class GatedMultimodalFusion(nn.Module):
    """Project each modality to a shared space and mix them with a learned, per-item softmax gate."""

    def __init__(self, dims: dict[str, int], out_dim: int):
        super().__init__()
        self.names = list(dims)
        self.proj = nn.ModuleDict({k: nn.Sequential(nn.Linear(d, out_dim), nn.LayerNorm(out_dim)) for k, d in dims.items()})
        self.gate = nn.Linear(sum(dims.values()), len(dims))

    def weights(self, feats: dict[str, torch.Tensor], present: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        logits = self.gate(torch.cat([feats[k] for k in self.names], dim=-1))
        if present:
            cols = [logits[:, j].masked_fill(present[k] <= 0, -1e4) if k in present else logits[:, j]
                    for j, k in enumerate(self.names)]
            logits = torch.stack(cols, dim=-1)
        return torch.softmax(logits, dim=-1)

    def forward(self, feats: dict[str, torch.Tensor], present: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        w = self.weights(feats, present)
        h = torch.stack([self.proj[k](feats[k]) for k in self.names], dim=1)
        return (w.unsqueeze(-1) * h).sum(1)


class ItemTower(nn.Module):
    def __init__(self, n_items: int, text: np.ndarray, image: np.ndarray, image_mask: np.ndarray,
                 genres: np.ndarray, dim: int = TWO_TOWER_EMBED_DIM, hidden: int = TWO_TOWER_HIDDEN_DIM,
                 id_dropout: float = TWO_TOWER_ID_DROPOUT):
        super().__init__()
        self.n_items = n_items
        self.id_dropout = id_dropout
        self.id_emb = nn.Embedding(n_items + 1, dim, padding_idx=n_items)  # index n_items = "no ID"
        for name, arr in (("text", text), ("image", image), ("image_mask", image_mask), ("genres", genres)):
            self.register_buffer(name, torch.as_tensor(arr, dtype=torch.float32))
        self.register_buffer("warm", torch.zeros(n_items, dtype=torch.bool))
        self.fusion = GatedMultimodalFusion({"text": text.shape[1], "image": image.shape[1], "genres": genres.shape[1]}, dim)
        self.mlp = nn.Sequential(nn.Linear(2 * dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, items: torch.Tensor) -> torch.Tensor:
        ids = torch.where(self.warm[items], items, torch.full_like(items, self.n_items))
        if self.training and self.id_dropout > 0:
            drop = torch.rand(items.shape, device=items.device) < self.id_dropout
            ids = torch.where(drop, torch.full_like(ids, self.n_items), ids)
        content = self.fusion({"text": self.text[items], "image": self.image[items], "genres": self.genres[items]},
                              present={"image": self.image_mask[items]})
        return F.normalize(self.mlp(torch.cat([self.id_emb(ids), content], dim=-1)), dim=-1)


class UserTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = TWO_TOWER_EMBED_DIM, hidden: int = TWO_TOWER_HIDDEN_DIM):
        super().__init__()
        self.n_items = n_items
        self.user_emb = nn.Embedding(n_users, dim)
        self.hist_emb = nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.mlp = nn.Sequential(nn.Linear(2 * dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, users: torch.Tensor, hist: torch.Tensor, exclude: torch.Tensor | None = None) -> torch.Tensor:
        mask = hist != self.n_items
        if exclude is not None:
            mask = mask & (hist != exclude[:, None])
        h = self.hist_emb(hist) * mask.unsqueeze(-1)
        pooled = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return F.normalize(self.mlp(torch.cat([self.user_emb(users), pooled], dim=-1)), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, modalities: dict[str, np.ndarray], **kw):
        super().__init__()
        self.item_tower = ItemTower(n_items, modalities["text"], modalities["image"], modalities["image_mask"],
                                    modalities["genres"], **kw)
        self.user_tower = UserTower(n_users, n_items)

    @torch.no_grad()
    def export_items(self, batch: int = 8192) -> np.ndarray:
        self.eval()
        n = self.item_tower.n_items
        return np.concatenate([self.item_tower(torch.arange(s, min(s + batch, n))).numpy() for s in range(0, n, batch)])

    @torch.no_grad()
    def export_users(self, hist: np.ndarray, batch: int = 8192) -> np.ndarray:
        self.eval()
        out = []
        for s in range(0, len(hist), batch):
            users = torch.arange(s, min(s + batch, len(hist)))
            out.append(self.user_tower(users, torch.as_tensor(hist[s:s + batch])).numpy())
        return np.concatenate(out)


def in_batch_softmax_loss(u: torch.Tensor, v: torch.Tensor, items: torch.Tensor, log_q: torch.Tensor,
                          temperature: float) -> torch.Tensor:
    logits = (u @ v.T) / temperature - log_q[items][None, :]
    same = items[None, :] == items[:, None]
    logits = logits.masked_fill(same & ~torch.eye(len(items), dtype=torch.bool, device=u.device), -1e4)
    return F.cross_entropy(logits, torch.arange(len(items), device=u.device))


@torch.no_grad()
def quick_recall(model: TwoTower, hist: np.ndarray, seen: UserHistory, target, k: int = 100, max_users: int = 2000) -> float:
    users = np.unique(target["uidx"].to_numpy())[:max_users]
    if not len(users):
        return float("nan")
    item_vecs = torch.as_tensor(model.export_items())
    u_vecs = model.user_tower(torch.as_tensor(users), torch.as_tensor(hist[users]))
    scores = (u_vecs @ item_vecs.T).numpy()
    k = min(k, scores.shape[1] - 1)
    for row, u in enumerate(users):
        scores[row, seen.items(u)] = -np.inf
    topk = np.argpartition(-scores, k, axis=1)[:, :k]
    rel = target.groupby("uidx")["iidx"].apply(set)
    return float(np.mean([len(set(topk[r]) & rel[u]) / min(len(rel[u]), k) for r, u in enumerate(users)]))


def train(epochs: int = TWO_TOWER_EPOCHS, batch_size: int = TWO_TOWER_BATCH_SIZE, lr: float = TWO_TOWER_LR,
          temperature: float = TWO_TOWER_TEMPERATURE, seed: int = RANDOM_SEED) -> TwoTower:
    set_seed(seed)
    ds = load_dataset(with_test=False)
    modalities = load_modalities()
    n_users, n_items = ds.n_users, ds.n_items

    hist_fit = UserHistory.from_frame(ds.train, n_users)
    hist_full = UserHistory.from_frame(ds.train_val, n_users)
    H_fit = last_positive_history(hist_fit, n_items, TWO_TOWER_HISTORY_LEN, POSITIVE_RATING)
    H_full = last_positive_history(hist_full, n_items, TWO_TOWER_HISTORY_LEN, POSITIVE_RATING)

    pos = ds.train[ds.train["rating"] >= POSITIVE_RATING]
    u_all = torch.as_tensor(pos["uidx"].to_numpy(np.int64))
    i_all = torch.as_tensor(pos["iidx"].to_numpy(np.int64))
    freq = np.bincount(pos["iidx"].to_numpy(), minlength=n_items).astype(np.float64) + 1.0
    log_q = torch.as_tensor(np.log(freq / freq.sum()), dtype=torch.float32)
    H_fit_t = torch.as_tensor(H_fit)

    model = TwoTower(n_users, n_items, modalities)
    model.item_tower.warm[i_all.unique()] = True
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    logger.info("Two-tower: %d users, %d items, %d positives, %d epochs", n_users, n_items, len(u_all), epochs)

    val_pos = ds.val[ds.val["rating"] >= POSITIVE_RATING]
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(u_all))
        total, steps = 0.0, 0
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            users, items = u_all[b], i_all[b]
            u_vec = model.user_tower(users, H_fit_t[users], exclude=items)
            v_vec = model.item_tower(items)
            loss = in_batch_softmax_loss(u_vec, v_vec, items, log_q, temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
        r = quick_recall(model, H_fit, hist_fit, val_pos)
        logger.info("[two-tower] epoch %d  loss=%.4f  val_recall@100=%.4f", epoch + 1, total / max(steps, 1), r)

    torch.save(model.state_dict(), MODEL_DIR / "two_tower.pt")
    item_vecs = l2_normalize(model.export_items())
    np.save(SERVING_DIR / "item_tt.npy", item_vecs)
    np.save(SERVING_DIR / "user_tt.npy", l2_normalize(model.export_users(H_full)))
    np.save(EMBEDDING_DIR / "user_tt_fit.npy", l2_normalize(model.export_users(H_fit)))
    logger.info("Exported %d item and %d user two-tower embeddings", len(item_vecs), n_users)
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=TWO_TOWER_EPOCHS)
    p.add_argument("--batch-size", type=int, default=TWO_TOWER_BATCH_SIZE)
    a = p.parse_args()
    train(a.epochs, a.batch_size)
