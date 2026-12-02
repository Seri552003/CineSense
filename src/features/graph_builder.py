"""
User-item-actor-director-genre interaction graph for LightGCN (Week 4).

Nodes are laid out as ``[users | items | entities]`` where entities are
directors, top-billed actors and genres. Edges:

* user - item   for every positive (rating >= 4) training interaction
* item - entity for each item's director, top cast and genres

Entity edges let embeddings flow to movies nobody has rated yet (cold start).
The symmetric normalised adjacency D^-1/2 A D^-1/2 is returned as scipy CSR;
we use scipy instead of NetworkX because ML-25M has ~12M positive edges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import LIGHTGCN_TOP_CAST


def build_entity_edges(items: pd.DataFrame, top_cast: int = LIGHTGCN_TOP_CAST):
    """Return (item_idx, entity_idx, entity_names)."""
    vocab: dict[str, int] = {}
    rows, cols = [], []

    def add(i: int, key: str) -> None:
        j = vocab.setdefault(key, len(vocab))
        rows.append(i)
        cols.append(j)

    for row in items.itertuples(index=False):
        if row.director:
            add(row.iidx, f"director:{row.director}")
        for actor in list(row.cast)[:top_cast]:
            add(row.iidx, f"actor:{actor}")
        for g in row.genres:
            add(row.iidx, f"genre:{g}")

    # entities attached to a single movie add no information - drop them
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    counts = np.bincount(cols, minlength=len(vocab)) if len(cols) else np.zeros(0, int)
    keep_ent = np.where(counts >= 2)[0]
    remap = -np.ones(len(vocab), dtype=np.int64)
    remap[keep_ent] = np.arange(len(keep_ent))
    mask = remap[cols] >= 0 if len(cols) else np.zeros(0, bool)
    names = np.array(list(vocab.keys()), dtype=object)[keep_ent]
    return rows[mask], remap[cols[mask]], list(names)


def build_adjacency(user_idx: np.ndarray, item_idx: np.ndarray, n_users: int, n_items: int,
                    ent_item: np.ndarray | None = None, ent_idx: np.ndarray | None = None,
                    n_entities: int = 0) -> sp.csr_matrix:
    n = n_users + n_items + n_entities
    r = [user_idx, n_users + item_idx]
    c = [n_users + item_idx, user_idx]
    if ent_item is not None and len(ent_item):
        e = n_users + n_items + ent_idx
        r += [n_users + ent_item, e]
        c += [e, n_users + ent_item]
    rows, cols = np.concatenate(r), np.concatenate(c)
    adj = sp.coo_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, n)).tocsr()
    adj.data[:] = 1.0  # collapse duplicate edges
    deg = np.asarray(adj.sum(1)).ravel()
    d_inv = np.power(deg, -0.5, where=deg > 0, out=np.zeros_like(deg))
    d = sp.diags(d_inv)
    return (d @ adj @ d).tocsr().astype(np.float32)


def to_torch_sparse(adj: sp.csr_matrix):
    import warnings

    import torch

    adj = adj.tocsr()
    adj.sort_indices()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # "sparse CSR is beta" notices
        return torch.sparse_csr_tensor(torch.from_numpy(adj.indptr.astype(np.int64)),
                                       torch.from_numpy(adj.indices.astype(np.int64)),
                                       torch.from_numpy(adj.data), size=adj.shape)
