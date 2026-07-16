"""The four reusable protocol diagnostics."""
from __future__ import annotations

from bundlebench.baselines import CoOccurrence, cooc_matrix
from bundlebench.data import CompletionData
from bundlebench.diagnostics import (
    decode_tau0,
    oracle_ceiling,
    popularity_triviality,
    shortlist_hit_at_1,
)


def _paired_world():
    train = [[k, k + 50] for k in range(50)] * 20
    obs = [[k] for k in range(10)]
    gt = [[k + 50] for k in range(10)]
    return CompletionData("toy", 100, train, obs, gt)


def test_decode_tau0_bounds():
    assert decode_tau0([[1, 2, 3]], [[1, 2, 3]]) == 0.0  # identical -> stable
    assert decode_tau0([[1, 2]], [[3, 4]]) == 1.0  # disjoint -> fully sampler-driven


def test_oracle_ceiling_full_catalog_is_one():
    data = _paired_world()
    cooc = CoOccurrence(cooc_matrix(data.train, data.n_items))
    # with top_m == catalog size every gt item is trivially surfaced
    assert oracle_ceiling(cooc, data, top_m=data.n_items)["oracle_recall@top_m"] == 1.0


def test_shortlist_hit_at_1_recovers_strong_signal():
    data = _paired_world()
    cooc = CoOccurrence(cooc_matrix(data.train, data.n_items))
    # co-occurrence knows the exact complement, so it tops the rho-pool nearly always
    assert shortlist_hit_at_1(cooc, data, rho=100, seed=0) > 0.5


def test_popularity_triviality_structure():
    out = popularity_triviality(_paired_world(), rho=100, seed=0)
    assert set(out) == {"shortlist_hit@1", "full_catalog_hit@1", "inflation"}
    assert 0.0 <= out["shortlist_hit@1"] <= 1.0


def test_shortlist_hit_at_1_pessimistic_tie_break():
    """A tie between gt and a negative must NOT count as a hit (pessimistic tie-break).

    Construction:
    - catalog of 4 items: obs=0, gt=1, neg_tied=2, neg_clear=3
    - scorer assigns score 1.0 to both item 1 (gt) and item 2 (tied negative), 0.0 elsewhere
    - rho=2 so pool = {gt, one negative}
    - when the drawn negative is item 2 the scores tie; pessimism requires a miss (0.0)
    - when the drawn negative is item 3 the gt is strictly higher: that is a valid hit (1.0)

    We use a deterministic scorer and fix the pool so that ONLY item 2 is available as a
    negative (catalog=3, so only item 2 is a non-excluded candidate), guaranteeing a tie every
    run.
    """
    import numpy as np

    from bundlebench.data import CompletionData
    from bundlebench.diagnostics import shortlist_hit_at_1

    # Catalog = 3 items: 0 (observed), 1 (gt), 2 (only available negative).
    # Scorer gives 1.0 to both gt=1 and the negative=2 → exact tie every time.
    class TiedScorer:
        def score(self, obs: list[int]) -> np.ndarray:
            s = np.zeros(3, dtype=np.float64)
            s[1] = 1.0  # gt item
            s[2] = 1.0  # only negative — exact tie with gt
            return s

    train = [[0, 1]] * 5
    obs = [[0]]
    gt = [[1]]
    data = CompletionData("toy_tie", 3, train, obs, gt)

    # rho=2: pool = {gt=1, exactly one negative=2}; tie is guaranteed.
    # Pessimistic rule: gt must be STRICTLY above all negatives → must be 0.0 (miss).
    for seed in range(5):
        h = shortlist_hit_at_1(TiedScorer(), data, rho=2, seed=seed)
        assert h == 0.0, (
            f"seed={seed}: expected 0.0 (pessimistic tie-break) but got {h}"
        )
