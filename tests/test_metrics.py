"""Metrics: set overlap, OAS, and full-catalog ranking."""
from __future__ import annotations

import numpy as np

from bundlebench.metrics import (
    f1_jaccard,
    oas,
    rank_metrics_multigt_per_example,
    top_set,
)


def test_f1_jaccard_exact_partial_disjoint():
    assert f1_jaccard([1, 2, 3], [1, 2, 3])["f1"] == 1.0
    half = f1_jaccard([1, 2], [2, 3])  # one of two correct -> P=R=0.5
    assert abs(half["f1"] - 0.5) < 1e-9 and abs(half["jaccard"] - 1 / 3) < 1e-9
    assert f1_jaccard([9], [1])["f1"] == 0.0


def test_oas_identical_is_one():
    feats = np.eye(5, dtype=np.float32)  # already unit rows
    assert abs(oas([0, 1], [0, 1], feats) - 1.0) < 1e-6


def test_top_set_masks_observed_and_picks_topk():
    scores = np.array([0.1, 0.9, 0.5, 0.8, 0.2])
    assert top_set(scores, 2) == [1, 3]
    assert top_set(scores, 2, observed=[1]) == [3, 2]


def test_ranking_metrics_known():
    # item 0 best, item 4 worst; gt={0} -> rank 1; gt={4} -> rank 5
    scores = np.array([[0.9, 0.1, 0.2, 0.3, 0.0]])
    hit = rank_metrics_multigt_per_example(scores, [[0]], ks=(1, 5))
    assert hit["hit@1"][0] == 1.0 and hit["recall@1"][0] == 1.0
    miss = rank_metrics_multigt_per_example(scores, [[4]], ks=(1, 5))
    assert miss["hit@1"][0] == 0.0 and miss["recall@5"][0] == 1.0
    assert abs(miss["mrr"][0] - 0.2) < 1e-9  # rank 5 -> 1/5
