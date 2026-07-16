"""DDBC decode adapter: slot-pool scoring, faithful greedy retrieval, precomputed scorer."""
from __future__ import annotations

import numpy as np
import pytest

from bundlebench.data import CompletionData
from bundlebench.ddbc import PrecomputedScorer, greedy_from_sims, slot_pool_scores, unit_normalize
from bundlebench.protocol import evaluate, summarize


def _catalog(n_items: int = 6, d: int = 4) -> np.ndarray:
    rng = np.random.default_rng(0)
    return unit_normalize(rng.standard_normal((n_items, d)).astype(np.float32))


def test_slot_pool_scores_recovers_argmax_retrieval():
    item_unit = _catalog()
    recon = item_unit[[2, 4]]  # two slots decoded exactly onto items 2 and 4
    s = slot_pool_scores(recon, item_unit)
    assert s.shape == (6,)
    assert set(np.argsort(-s)[:2]) == {2, 4}


def test_slot_pool_scores_masks_observed_and_validates_pool():
    item_unit = _catalog()
    s = slot_pool_scores(item_unit[[2]], item_unit, observed=[2])
    assert s[2] == -np.inf
    mean_s = slot_pool_scores(item_unit[[2, 4]], item_unit, pool="mean")
    assert mean_s.shape == (6,)
    with pytest.raises(ValueError, match="pool"):
        slot_pool_scores(item_unit[[2]], item_unit, pool="median")


def test_greedy_from_sims_is_without_replacement():
    # both slots prefer candidate 0; the second must fall back to its next-best
    sims = np.array([[0.9, 0.1, 0.0], [0.8, 0.7, 0.2]])
    picks = greedy_from_sims(sims, np.array([10, 11, 12]), n_pick=2)
    assert picks == [10, 11]


def test_precomputed_scorer_serves_rows_in_test_order():
    data = CompletionData("toy", 4, [[0, 1]], [[0], [1]], [[1], [0]])
    scores = np.array([[0.0, 9.0, 0.0, 0.0], [9.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    sc = PrecomputedScorer("ddbc", scores)
    means = summarize(evaluate(data, [sc]))["ddbc"]
    assert means["hit@1"] == 1.0 and means["f1"] == 1.0
    with pytest.raises(IndexError, match="reset"):
        sc.score([0])
    sc.reset()
    np.testing.assert_array_equal(sc.score([0]), scores[0])
