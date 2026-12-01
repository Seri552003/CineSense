"""
LightGCN graph re-ranking model (Week 4; He et al., SIGIR 2020).

Embeddings for users, items and metadata entities (directors, actors, genres)
are propagated over the normalised graph from ``graph_builder`` for K layers
without feature transforms or non-linearities; the final embedding is the
mean of all layers. Trained with BPR loss on (user, positive, random negative)
triples. The exported user/item embeddings score the two-tower candidates in
the re-ranking stage.

Usage:
    python -m src.models.lightgcn [--epochs 20] [--steps-per-epoch N]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.config import (LIGHTGCN_BATCH_SIZE, LIGHTGCN_EMBED_DIM, LIGHTGCN_EPOCHS, LIGHTGCN_LR, LIGHTGCN_NUM_LAYERS,
                        LIGHTGCN_REG, MODEL_DIR, POSITIVE_RATING, RANDOM_SEED, SERVING_DIR)
from src.data.loaders import load_dataset
from src.features.graph_builder import build_adjacency, build_entity_edges, to_torch_sparse
from src.utils import get_logger, save_json, set_seed

logger = get_logger(__name__)


class LightGCN(nn.Module):
    def __init__(self, n_nodes: int, n_users: int, n_items: int, adj: torch.Tensor,
                 dim: int = LIGHTGCN_EMBED_DIM, n_layers: int = LIGHTGCN_NUM_LAYERS):
        super().__init__()
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.adj = adj
        self.emb = nn.Embedding(n_nodes, dim)
        nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self) -> torch.Tensor:
        x = self.emb.weight
        layers = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.adj, x)
            layers.append(x)
        return torch.stack(layers).mean(0)

    def split(self, all_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return all_emb[: self.n_users], all_emb[self.n_users: self.n_users + self.n_items]

    def bpr_loss(self, users, pos, neg, reg: float = LIGHTGCN_REG):
        u_all, i_all = self.split(self.propagate())
        u, p, n = u_all[users], i_all[pos], i_all[neg]
        loss = -F.logsigmoid((u * p).sum(-1) - (u * n).sum(-1)).mean()
        ego = self.emb.weight
        l2 = (ego[users].pow(2).sum() + ego[self.n_users + pos].pow(2).sum()
              + ego[self.n_users + neg].pow(2).sum()) / (2 * len(users))
        return loss + reg * l2


def build_graph(ds):
    pos = ds.train[ds.train["rating"] >= POSITIVE_RATING]
    ent_item, ent_idx, ent_names = build_entity_edges(ds.items)
    adj = build_adjacency(pos["uidx"].to_numpy(), pos["iidx"].to_numpy(), ds.n_users, ds.n_items,
                          ent_item, ent_idx, len(ent_names))
    logger.info("Graph: %d users, %d items, %d entities, %d user-item edges, %d item-entity edges, nnz=%d",
                ds.n_users, ds.n_items, len(ent_names), len(pos), len(ent_item), adj.nnz)
    return pos, adj, len(ent_names)


def train(epochs: int = LIGHTGCN_EPOCHS, steps_per_epoch: int | None = None, batch_size: int = LIGHTGCN_BATCH_SIZE,
          lr: float = LIGHTGCN_LR, seed: int = RANDOM_SEED) -> LightGCN:
    set_seed(seed)
    ds = load_dataset(with_test=False)
    pos, adj, n_ent = build_graph(ds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LightGCN(adj.shape[0], ds.n_users, ds.n_items, to_torch_sparse(adj).to(device)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    users = torch.as_tensor(pos["uidx"].to_numpy(np.int64), device=device)
    items = torch.as_tensor(pos["iidx"].to_numpy(np.int64), device=device)
    n_steps = steps_per_epoch or max(1, len(users) // batch_size)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for _ in range(n_steps):
            b = torch.randint(0, len(users), (batch_size,), device=device)
            neg = torch.randint(0, ds.n_items, (batch_size,), device=device)
            loss = model.bpr_loss(users[b], items[b], neg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        logger.info("[LightGCN] epoch %d/%d  bpr_loss=%.4f", epoch + 1, epochs, total / n_steps)

    with torch.no_grad():
        model.eval()
        u_emb, i_emb = (t.cpu() for t in model.split(model.propagate()))
    torch.save(model.state_dict(), MODEL_DIR / "lightgcn.pt")
    np.save(SERVING_DIR / "user_gcn.npy", u_emb.numpy().astype(np.float32))
    np.save(SERVING_DIR / "item_gcn.npy", i_emb.numpy().astype(np.float32))
    save_json({"n_entities": n_ent, "layers": model.n_layers, "dim": int(u_emb.shape[1])},
              SERVING_DIR / "lightgcn_meta.json")
    logger.info("Exported LightGCN embeddings: users %s, items %s", tuple(u_emb.shape), tuple(i_emb.shape))
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=LIGHTGCN_EPOCHS)
    p.add_argument("--steps-per-epoch", type=int, default=None)
    a = p.parse_args()
    train(a.epochs, a.steps_per_epoch)
