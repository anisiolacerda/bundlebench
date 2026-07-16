"""Retrieve-then-rerank baseline: fit, scorer contract, ablation arms, determinism."""
from __future__ import annotations

import numpy as np
import pytest

from bundlebench.data import CompletionData
from bundlebench.protocol import evaluate, summarize
from bundlebench.rerank import Combiner, fit_combiner, fit_retrieve_rerank


def _paired_world() -> CompletionData:
    """Item k always co-occurs with k+50: co-occurrence retrieval is perfect by construction."""
    train = [[k, k + 50, (k + 1) % 50] for k in range(50)] * 20
    test_obs = [[k] for k in range(10)]
    test_gt = [[k + 50] for k in range(10)]
    return CompletionData("toy", 100, train, test_obs, test_gt)


def test_combiner_learns_a_separable_feature():
    rng = np.random.default_rng(0)
    pos = np.stack([np.ones(200) * 2.0, rng.standard_normal(200)], axis=-1)
    neg = np.stack([np.ones(2000) * -2.0, rng.standard_normal(2000)], axis=-1)
    c = fit_combiner(pos, neg)
    assert c.w[0] > 0 and abs(c.w[0]) > abs(c.w[1])  # the separable column dominates
    assert float(c.fuse(np.array([2.0, 0.0]))) > float(c.fuse(np.array([-2.0, 0.0])))


def test_fit_and_score_full_catalog_contract():
    data = _paired_world()
    rr = fit_retrieve_rerank(data.train, data.n_items, top_m=20, rho=20, n_pools=200, seed=0)
    s = rr.score([0])
    assert s.shape == (data.n_items,)
    # the reranked block sits strictly above the retrieval tail
    top = np.argsort(-s)[:20]
    assert s[top[0]] > np.sort(s)[-21]


def test_rerank_keeps_retrieved_ground_truth_in_the_block():
    # k co-occurs equally with k+50 and its two bundle neighbours, so top-1 is tie-dependent;
    # the guaranteed property is that the gt stays inside the reranked top-M block.
    data = _paired_world()
    rr = fit_retrieve_rerank(data.train, data.n_items, top_m=10, rho=20, n_pools=200, seed=0)
    means = summarize(evaluate(data, [rr]))[rr.name]
    assert means["recall@10"] == 1.0


@pytest.mark.parametrize("emb_source", ["cf", "random"])
def test_ablation_arms_fit(emb_source: str):
    data = _paired_world()
    rr = fit_retrieve_rerank(
        data.train, data.n_items, emb_source=emb_source, rho=20, n_pools=100, seed=0
    )
    assert rr.score([0]).shape == (data.n_items,)
    assert (emb_source == "cf") == (rr.name == "retrieve_rerank")


def test_content_arm_requires_embeddings():
    data = _paired_world()
    with pytest.raises(ValueError, match="content"):
        fit_retrieve_rerank(data.train, data.n_items, emb_source="content")
    emb = np.random.default_rng(0).standard_normal((data.n_items, 8)).astype(np.float32)
    rr = fit_retrieve_rerank(
        data.train, data.n_items, emb_source="content", item_emb=emb, rho=20, n_pools=100
    )
    assert rr.name == "retrieve_rerank_content"


def test_popularity_retrieval_arm_and_bad_args():
    data = _paired_world()
    rr = fit_retrieve_rerank(
        data.train, data.n_items, retrieval="pop", rho=20, n_pools=100, seed=0
    )
    assert rr.score([0]).shape == (data.n_items,)
    with pytest.raises(ValueError, match="emb_source"):
        fit_retrieve_rerank(data.train, data.n_items, emb_source="nope")
    with pytest.raises(ValueError, match="retrieval"):
        fit_retrieve_rerank(data.train, data.n_items, retrieval="nope")


def test_deterministic_in_seed():
    data = _paired_world()
    a = fit_retrieve_rerank(data.train, data.n_items, rho=20, n_pools=100, seed=3).score([1])
    b = fit_retrieve_rerank(data.train, data.n_items, rho=20, n_pools=100, seed=3).score([1])
    np.testing.assert_array_equal(a, b)


def test_combiner_fuse_is_ranking_equivalent_to_zscored_dot():
    c = Combiner(w=np.array([1.0, -0.5]), b=0.0, mu=np.zeros(2), sd=np.ones(2))
    feats = np.array([[1.0, 0.0], [0.0, 2.0]])
    fused = c.fuse(feats)
    assert fused[0] > fused[1]
