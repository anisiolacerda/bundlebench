"""Protocol B: full-catalog bundle-completion evaluation (Algorithm 1 in the paper).

Every method scores the whole catalog from the observed seed; the observed items are masked, the
held-out items are scored among *all* items (no negative sampling). Both DDBC's set metrics
(F1/Jaccard, and OAS when item features are supplied) and full-catalog ranking metrics (hit@1, MRR,
recall@k) are reported per test bundle, so any two methods can be compared with a paired test.

A *scorer* is any object with a ``name: str`` attribute and a ``score(observed) -> np.ndarray``
method
returning a length-``n_items`` score vector -- e.g. the baselines in :mod:`bundlebench.baselines`
or the
learned models in :mod:`bundlebench.neural`.
"""
from __future__ import annotations

import numpy as np

from .data import CompletionData
from .metrics import DEFAULT_KS, f1_jaccard, oas, rank_metrics_multigt_per_example, top_set

SET_KEYS = ("f1", "jaccard")


def evaluate(
    data: CompletionData, scorers: list, *, ks: tuple[int, ...] = DEFAULT_KS,
    item_unit: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Run Protocol B for every scorer over every test bundle.

    Returns ``{method_name: {metric: per-example array of length n_test}}``. OAS is included only
    when
    ``item_unit`` (row-unit-normalised item features) is supplied -- the breadth catalogs have none.
    """
    rank_keys = ["hit@1", "mrr", *[f"recall@{k}" for k in ks]]
    set_keys = [*SET_KEYS, *(["oas"] if item_unit is not None else [])]
    n = data.n_test
    acc = {s.name: {k: np.full(n, np.nan) for k in (*set_keys, *rank_keys)} for s in scorers}
    for i, (obs, gt) in enumerate(zip(data.test_observed, data.test_heldout, strict=True)):
        n_pick = len(gt)
        o = np.asarray(obs, dtype=np.int64)
        for s in scorers:
            sc = np.asarray(s.score(obs), dtype=np.float32).ravel()
            sc[o[o < data.n_items]] = -np.inf  # mask the observed seed
            pred = top_set(sc, n_pick)
            fj = f1_jaccard(pred, gt)
            acc[s.name]["f1"][i] = fj["f1"]
            acc[s.name]["jaccard"][i] = fj["jaccard"]
            if item_unit is not None:
                acc[s.name]["oas"][i] = oas(pred, gt, item_unit)
            rm = rank_metrics_multigt_per_example(sc[None, :], [gt], ks)
            for k in rank_keys:
                acc[s.name][k][i] = rm[k][0]
    return acc


def summarize(acc: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, float]]:
    """Mean each per-example metric array over the test set."""
    return {
        m: {k: float(np.nanmean(v)) if np.isfinite(v).any() else 0.0 for k, v in d.items()}
        for m, d in acc.items()
    }
