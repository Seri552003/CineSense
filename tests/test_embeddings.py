"""Tests for text/multimodal features and the interaction graph."""

import numpy as np
import pandas as pd
import pytest

from src.features.graph_builder import build_adjacency, build_entity_edges
from src.features.multimodal import fuse, genre_matrix
from src.features.text_embeddings import build_item_documents, encode_tfidf


def _items():
    return pd.DataFrame({
        "iidx": [0, 1, 2],
        "clean_title": ["Alpha", "Beta", "Gamma"],
        "genres": [["Drama"], ["Drama", "Crime"], ["Comedy"]],
        "overview": ["a sad story", "a crime story", "a funny story"],
        "director": ["Dee", "Dee", ""],
        "cast": [["Ann"], ["Ann", "Bob"], []],
    })


def test_item_documents_include_metadata():
    docs = build_item_documents(_items())
    assert "Directed by Dee" in docs[0] and "Starring Ann" in docs[1] and "Genres: Comedy" in docs[2]


def test_tfidf_fallback_shape_and_norm():
    emb = encode_tfidf(build_item_documents(_items()), dim=16)
    assert emb.shape == (3, 16)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)


def test_fusion_handles_missing_images():
    rng = np.random.default_rng(0)
    n = 40
    text, image = rng.normal(size=(n, 32)), rng.normal(size=(n, 24))
    mask = (rng.random(n) > 0.5).astype(np.float32)
    genres = (rng.random((n, 5)) > 0.5).astype(np.float32)
    z = fuse(text, image, mask, genres, out_dim=16)
    assert z.shape == (n, 16)
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)
    z2 = fuse(text, image, np.zeros(n, np.float32), genres, out_dim=16)  # no images at all
    assert np.isfinite(z2).all()


def test_genre_matrix():
    g = genre_matrix(_items())
    assert g.shape[0] == 3 and g.sum() == 4


def test_graph_entities_and_normalised_adjacency():
    items = _items()
    ent_item, ent_idx, names = build_entity_edges(items)
    assert "director:Dee" in names and "actor:Ann" in names and "genre:Drama" in names
    assert "actor:Bob" not in names and "genre:Comedy" not in names  # single-movie entities dropped
    adj = build_adjacency(np.array([0, 0, 1]), np.array([0, 1, 2]), 2, 3, ent_item, ent_idx, len(names))
    dense = adj.toarray()
    np.testing.assert_allclose(dense, dense.T, atol=1e-6)
    assert dense.shape == (2 + 3 + len(names),) * 2
    assert np.all(np.linalg.eigvalsh(dense) <= 1 + 1e-5)  # D^-1/2 A D^-1/2 has spectrum in [-1, 1]


def test_gated_fusion_masks_missing_image():
    torch = pytest.importorskip("torch")
    from src.models.two_tower import GatedMultimodalFusion

    f = GatedMultimodalFusion({"text": 8, "image": 6, "genres": 3}, 4)
    feats = {"text": torch.randn(5, 8), "image": torch.randn(5, 6), "genres": torch.randn(5, 3)}
    present = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
    w = f.weights(feats, {"image": present})
    assert f(feats, {"image": present}).shape == (5, 4)
    np.testing.assert_allclose(w.sum(-1).detach().numpy(), 1.0, atol=1e-6)
    img = f.names.index("image")
    assert (w[present == 0, img] < 1e-6).all()      # no image -> zero image weight
    assert (w[present == 1, img] > 1e-6).all()
