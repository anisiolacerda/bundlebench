"""Bundle-completion metrics, scored over the full catalog.

Two metric families, both computed against the whole catalog (no negative sampling):

* **Set metrics** -- :func:`f1_jaccard` and :func:`oas` (Optimal Alignment Score) are DDBC's *own*
  set-level metrics (Tu et al., ICLR 2026, eq. 9); :func:`greedy_from_sims` reproduces DDBC's
  without-replacement set decode and :func:`top_set` turns any score vector into a comparable set.
* **Ranking metrics** -- :func:`rank_metrics_multigt` (averaged) and
  :func:`rank_metrics_multigt_per_example` (one row per test bundle, for paired significance) report
  hit@1, MRR, and recall@k of the held-out items ranked among *all* catalog items.

Pure numpy + scipy (Hungarian for OAS). No project-internal imports.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_KS: tuple[int, ...] = (1, 5, 10, 20, 50, 100)


# --------------------------------------------------------------------------- set metrics


def greedy_from_sims(sims: np.ndarray, cand_ids: np.ndarray, n_pick: int) -> list[int]:
    """Faithful DDBC retrieval: for each reconstructed slot, take the nearest candidate by cosine,
    WITHOUT replacement. ``sims`` (n_slots, |cand|) are slot-vs-candidate cosines; ``cand_ids``
    (|cand|,) are the catalog ids of the columns. Returns up to ``n_pick`` distinct ids in slot
    order.
    """
    cand_ids = np.asarray(cand_ids, dtype=np.int64)
    used = np.zeros(cand_ids.shape[0], dtype=bool)
    picks: list[int] = []
    for j in range(min(n_pick, sims.shape[0])):
        scored = np.where(used, -np.inf, sims[j])
        b = int(scored.argmax())
        used[b] = True
        picks.append(int(cand_ids[b]))
    return picks


def top_set(scores: np.ndarray, n_pick: int, *, observed: list[int] | None = None) -> list[int]:
    """Top-``n_pick`` items of a full-catalog score vector (excluding ``observed``) as a set."""
    s = np.array(scores, dtype=np.float64)
    if observed:
        obs = np.asarray(observed, dtype=np.int64)
        s[obs[obs < s.shape[0]]] = -np.inf
    return [int(i) for i in np.argsort(-s)[:n_pick]]


def f1_jaccard(pred_ids: list[int], gt_ids: list[int]) -> dict[str, float]:
    """Set-level F1 / Jaccard / precision / set-recall (DDBC eq. 9). With ``|pred| == |gt|``
    precision
    equals recall equals F1, but the general form is computed for robustness."""
    p = {int(x) for x in pred_ids}
    g = {int(x) for x in gt_ids}
    inter = len(p & g)
    prec = inter / len(p) if p else 0.0
    rec = inter / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    jac = inter / len(p | g) if (p | g) else 0.0
    return {"f1": f1, "jaccard": jac, "precision": prec, "recall_set": rec}


def oas(pred_ids: list[int], gt_ids: list[int], item_unit: np.ndarray) -> float:
    """Optimal Alignment Score (DDBC eq. 9): ``(1/|gt|)`` times the max-cosine bipartite matching
    between the predicted and gt items' features. ``item_unit`` MUST be row-unit-normalised (so the
    dot product is the cosine). Higher is better."""
    pf = item_unit[np.asarray(pred_ids, dtype=np.int64)]
    gf = item_unit[np.asarray(gt_ids, dtype=np.int64)]
    sim = pf @ gf.T
    r, c = linear_sum_assignment(1.0 - sim)  # maximise similarity == minimise (1 - sim)
    return float(sim[r, c].sum() / len(gt_ids))


def set_metrics(pred_ids: list[int], gt_ids: list[int], item_unit: np.ndarray) -> dict[str, float]:
    """All of DDBC's set metrics (F1/Jaccard/precision/set-recall/OAS) for one example."""
    out = f1_jaccard(pred_ids, gt_ids)
    out["oas"] = oas(pred_ids, gt_ids, item_unit)
    return out


# --------------------------------------------------------------------------- ranking metrics


def rank_metrics_multigt_per_example(
    scores: np.ndarray, gt_lists: list, ks: tuple[int, ...] = DEFAULT_KS
) -> dict[str, np.ndarray]:
    """Per-example multi-gt full-catalog metrics (one entry per row of ``scores``).

    ``scores`` (N, M); ``gt_lists`` is a length-N list of held-out item-id arrays (|gt| >= 1).
    recall@k = ``|top-k ∩ gt| / |gt|``; hit@1 is whether the best-ranked gt item is rank 1; MRR uses
    the first gt hit. Rows with empty gt get NaN so callers can drop them. Returning per-example
    values
    enables a paired test over the test bundles -- far more powerful than a seed-level test for a
    deterministic baseline.
    """
    n = scores.shape[0]
    keys = ["hit@1", "mrr", *[f"recall@{k}" for k in ks]]
    out = {key: np.full(n, np.nan, dtype=np.float64) for key in keys}
    for i in range(n):
        gt = np.asarray(gt_lists[i], dtype=np.int64)
        if gt.size == 0:
            continue
        ranks = (-scores[i]).argsort().argsort()[gt] + 1  # 1-based rank of each gt item
        best = int(ranks.min())
        out["hit@1"][i] = 1.0 if best == 1 else 0.0
        out["mrr"][i] = 1.0 / best
        for k in ks:
            out[f"recall@{k}"][i] = float((ranks <= k).sum()) / gt.size
    return out


def rank_metrics_multigt(
    scores: np.ndarray, gt_lists: list, ks: tuple[int, ...] = DEFAULT_KS
) -> dict[str, float]:
    """Averaged multi-gt full-catalog metrics (mean over test bundles of the per-example values)."""
    per = rank_metrics_multigt_per_example(scores, gt_lists, ks)
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else 0.0 for k, v in per.items()}
