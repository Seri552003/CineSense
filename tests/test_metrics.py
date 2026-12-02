"""Tests for src/evaluation/metrics.py."""

import math

import numpy as np
import pytest

from src.evaluation import metrics as m


def test_ndcg_perfect_and_known_value():
    assert m.ndcg_at_k([1, 2, 3], {1, 2, 3}, 3) == pytest.approx(1.0)
    assert m.ndcg_at_k([1, 2, 3], {2}, 3) == pytest.approx(1 / math.log2(3))
    assert m.ndcg_at_k([1, 2, 3], set(), 3) == 0.0
    assert m.ndcg_at_k([4, 5, 6], {1}, 3) == 0.0


def test_recall_precision_hit_mrr():
    ranked = [1, 2, 3, 4]
    assert m.recall_at_k(ranked, {2, 9}, 3) == pytest.approx(0.5)
    assert m.precision_at_k(ranked, {2, 9}, 2) == pytest.approx(0.5)
    assert m.hit_rate_at_k(ranked, {4}, 3) == 0.0
    assert m.hit_rate_at_k(ranked, {4}, 4) == 1.0
    assert m.mrr_at_k(ranked, {3}, 10) == pytest.approx(1 / 3)


def test_rmse_mae():
    assert m.rmse([1, 2], [1, 4]) == pytest.approx(math.sqrt(2))
    assert m.mae([1, 2], [1, 4]) == pytest.approx(1.0)
    assert math.isnan(m.rmse([], []))


def test_coverage_and_diversity():
    assert m.catalog_coverage([[0, 1], [1, 2]], 10) == pytest.approx(0.3)
    same = np.ones((3, 4))
    assert m.intra_list_diversity([[0, 1, 2]], same) == pytest.approx(0.0)
    ortho = np.eye(3)
    assert m.intra_list_diversity([[0, 1, 2]], ortho) == pytest.approx(1.0)


def test_latency_summary():
    s = m.latency_summary(list(range(1, 101)))
    assert s["n"] == 100 and s["p50_ms"] == pytest.approx(50.5) and s["max_ms"] == 100
