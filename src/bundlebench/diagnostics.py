"""The four reusable protocol diagnostics.

These are how a submitter shows a full-catalog result is real rather than a protocol artifact:

1. :func:`shortlist_hit_at_1` / :func:`shortlist_inflation` -- score a method under its own
   rho-pool shortlist *and* full-catalog; the ratio quantifies the over-claim a shortlist produces.
2. :func:`popularity_triviality` -- how well popularity alone does under a random-negative shortlist
   (if it scores well, the protocol rewards popularity, not completion).
3. :func:`decode_tau0` -- the do(T) sampler-noise null: the fraction of completed items that change
   between two decode runs of a stochastic model (a near-1 value means the decode is dominated by
   sampling noise, so an auxiliary term is not exercised at inference).
4. :func:`oracle_ceiling` -- the best full-catalog recall achievable given an oracle re-ranking of a
   method's own top-M candidates: separates a retrieval failure from a ranking failure.

All operate on the same scorer / data objects as the leaderboard.
"""
from __future__ import annotations

import numpy as np

from .data import CompletionData


def _sampled_negatives(rng, n_items: int, exclude: set[int], k: int) -> list[int]:
    """Draw up to ``k`` uniform ids not in ``exclude`` (the shortlist's popularity-trivial
    negatives).

    ``k`` is capped at the number of items actually available, so a catalog smaller than ``rho``
    simply
    yields a smaller pool instead of looping forever.
    """
    k = min(k, max(0, n_items - len(exclude)))
    out: list[int] = []
    while len(out) < k:
        cand = int(rng.integers(0, n_items))
        if cand not in exclude:
            out.append(cand)
            exclude.add(cand)
    return out


def shortlist_hit_at_1(
    scorer, data: CompletionData, *, rho: int = 100, seed: int = 0,
) -> float:
    """Mean hit@1 of a scorer under the rho-pool shortlist protocol.

    For each held-out item ``g`` the pool is ``{g}`` plus ``rho-1`` uniform negatives; ``g``
    scores a
    hit if it ranks first *within that pool*. This is the protocol BundleBench argues against;
    running
    a method here recovers its inflated shortlist number.
    """
    rng = np.random.default_rng(seed)
    hits: list[float] = []
    for obs, gt in zip(data.test_observed, data.test_heldout, strict=True):
        s = np.asarray(scorer.score(obs), dtype=np.float64).ravel()
        seen = set(int(x) for x in obs) | set(int(x) for x in gt)
        for g in gt:
            negs = _sampled_negatives(rng, data.n_items, set(seen), rho - 1)
            pool = np.array([int(g), *negs], dtype=np.int64)
            pool_scores = s[pool]
            gt_score = pool_scores[0]
            neg_scores = pool_scores[1:]
            if len(neg_scores) == 0:
                # No negatives in the pool (rho=1 or catalog exhausted); gt wins trivially.
                hits.append(1.0)
            else:
                # Pessimistic tie-break: gt is ranked last among items with the same score,
                # so a hit requires gt to score STRICTLY above every negative.
                hits.append(1.0 if float(gt_score) > float(np.max(neg_scores)) else 0.0)
    return float(np.mean(hits)) if hits else 0.0


def shortlist_inflation(
    scorer, data: CompletionData, full_catalog_hit_at_1: float, *, rho: int = 100, seed: int = 0,
) -> dict[str, float]:
    """Shortlist hit@1, full-catalog hit@1, and the inflation ratio (shortlist / full-catalog)."""
    sl = shortlist_hit_at_1(scorer, data, rho=rho, seed=seed)
    ratio = sl / full_catalog_hit_at_1 if full_catalog_hit_at_1 > 0 else float("inf")
    return {"shortlist_hit@1": sl, "full_catalog_hit@1": full_catalog_hit_at_1, "inflation": ratio}


def popularity_triviality(
    data: CompletionData, *, rho: int = 100, seed: int = 0,
) -> dict[str, float]:
    """How trivial the shortlist is: popularity's hit@1 under the rho-pool shortlist vs full-
    catalog.

    A large ``inflation`` means the shortlist rewards popularity rather than completion skill.
    """
    from .baselines import Popularity, cooc_matrix
    from .metrics import rank_metrics_multigt_per_example

    pop = Popularity(cooc_matrix(data.train, data.n_items))
    # full-catalog popularity hit@1
    full = []
    for obs, gt in zip(data.test_observed, data.test_heldout, strict=True):
        s = pop.score(obs).astype(np.float64).copy()
        o = np.asarray(obs, dtype=np.int64)
        s[o[o < data.n_items]] = -np.inf
        full.append(rank_metrics_multigt_per_example(s[None, :], [gt], ks=(1,))["hit@1"][0])
    full_h1 = float(np.nanmean(full)) if full else 0.0
    return shortlist_inflation(pop, data, full_h1, rho=rho, seed=seed)


def decode_tau0(pred_sets_a: list[list[int]], pred_sets_b: list[list[int]]) -> float:
    """Sampler-noise null: mean Jaccard distance between two independent decode runs.

    Computes ``tau0 = 1 - jaccard(A, B)`` for each bundle's pair of predicted sets A and B,
    then averages over all bundles.  Interpretation:

    - ``tau0 ≈ 0``: both decode runs produce nearly identical sets — the model is effectively
      deterministic, so auxiliary or causal terms have a real chance of shaping the output.
    - ``tau0 ≈ 1``: the two runs of the *same* model barely overlap, meaning the completed
      items are dominated by sampling noise.  In this regime an auxiliary term cannot be
      meaningfully credited with any observed metric gain, because the output would shift just
      as much under a trivial perturbation.

    Use this as a pre-condition check: if ``tau0`` is high, tighten decoding (reduce
    temperature / top-k) before attributing gains to a causal or personalization branch.
    """
    vals: list[float] = []
    for a, b in zip(pred_sets_a, pred_sets_b, strict=True):
        sa, sb = set(a), set(b)
        union = sa | sb
        vals.append(0.0 if not union else 1.0 - len(sa & sb) / len(union))
    return float(np.mean(vals)) if vals else 0.0


def oracle_ceiling(scorer, data: CompletionData, *, top_m: int = 500) -> dict[str, float]:
    """Best full-catalog recall an ideal re-ranker of the scorer's own top-M candidates could reach.

    For each test bundle, take the scorer's top-``top_m`` items (after masking the seed); the oracle
    ceiling is the fraction of held-out items present in that candidate set (recall@M). A low
    ceiling
    means a *retrieval* failure (the right items are never surfaced); a high ceiling with low actual
    score means a *ranking* failure (surfaced but mis-ordered) -- which a re-ranker could fix.
    """
    recalls: list[float] = []
    for obs, gt in zip(data.test_observed, data.test_heldout, strict=True):
        s = np.asarray(scorer.score(obs), dtype=np.float64).ravel()
        o = np.asarray(obs, dtype=np.int64)
        s[o[o < data.n_items]] = -np.inf
        cand = set(int(i) for i in np.argsort(-s)[:top_m])
        g = [int(x) for x in gt]
        recalls.append(sum(1 for x in g if x in cand) / len(g) if g else 0.0)
    rec = float(np.mean(recalls)) if recalls else 0.0
    return {"oracle_recall@top_m": rec, "top_m": float(top_m)}
