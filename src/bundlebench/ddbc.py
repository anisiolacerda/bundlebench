"""DDBC generative-decode adapter: score the SOTA diffusion model full-catalog, unchanged.

DDBC (Tu et al., ICLR 2026) completes a bundle by masked-diffusion sampling over RVQ item codes,
reconstructs each generated slot's embedding from those codes, and retrieves the nearest catalog
item by cosine in CLHE feature space. Its shipped evaluator scores that retrieval inside a
rho-pool shortlist that already contains the ground truth. This module re-reads the *identical*
decode output under Protocol B:

* :func:`slot_pool_scores` turns one example's reconstructed slot embeddings into a full-catalog
  score vector (score(item) = max cosine of the item to any reconstructed slot). The top of this
  ranking recovers DDBC's own argmax retrieval; the rest extends it to hit@1 / MRR / recall@k with
  no negative sampling.
* :func:`greedy_from_sims` (re-exported from :mod:`bundlebench.metrics`) is DDBC's faithful
  without-replacement set retrieval, used for the set-level metrics (F1/Jaccard/OAS) with the
  candidate pool widened to the whole catalog.
* :class:`PrecomputedScorer` wraps a ``(n_test, n_items)`` score matrix (e.g. the decode outputs
  produced from the archived checkpoints and token caches) as a Protocol-B scorer, so the same
  ``bundlebench.protocol.evaluate`` loop and paired tests run over DDBC as over every baseline.

The diffusion sampling itself is not re-implemented here: the trained checkpoints and RVQ token
caches exceed repository hosting and are archived with the paper's DOI record.
``scripts/eval_ddbc_fullcatalog.py`` consumes those artifacts end-to-end. Pure numpy.
"""
from __future__ import annotations

import numpy as np

from .metrics import greedy_from_sims

__all__ = ["unit_normalize", "slot_pool_scores", "greedy_from_sims", "PrecomputedScorer"]


def unit_normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalise each row; zero rows stay zero (eps guard)."""
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def slot_pool_scores(
    recon: np.ndarray,
    item_unit: np.ndarray,
    *,
    observed: list[int] | None = None,
    pool: str = "max",
) -> np.ndarray:
    """Full-catalog score vector from one example's reconstructed slot embeddings.

    ``recon`` (n_slots, D) are the decoded-slot embeddings (normalised here); ``item_unit``
    (n_items, D) MUST be row-unit-normalised by the caller (done once for the catalog).
    Score(item) = ``pool`` over slots of cosine(slot, item); ``pool`` is ``"max"`` (default,
    recovers DDBC's argmax retrieval at rank 1) or ``"mean"``. ``observed`` item ids are masked to
    -inf (never re-predict a seen item). Returns ``(n_items,)``.
    """
    rn = unit_normalize(recon)
    sims = rn @ item_unit.T  # (n_slots, n_items)
    if pool == "max":
        scores = sims.max(axis=0)
    elif pool == "mean":
        scores = sims.mean(axis=0)
    else:
        raise ValueError(f"pool must be 'max' or 'mean', got {pool!r}")
    scores = scores.astype(np.float32)
    if observed:
        obs = np.asarray(observed, dtype=np.int64)
        obs = obs[obs < scores.shape[0]]
        scores[obs] = -np.inf
    return scores


class PrecomputedScorer:
    """Serve a precomputed ``(n_test, n_items)`` score matrix row-by-row as a Protocol-B scorer.

    The evaluate loop calls ``score(observed)`` once per test bundle *in test order*; this scorer
    returns the matching row of ``scores`` and advances. It exists so a stochastic decode run
    (produced once, on GPU, from the archived artifacts) can enter the identical evaluation and
    significance harness as the deterministic baselines. Call :meth:`reset` before re-evaluating.
    """

    def __init__(self, name: str, scores: np.ndarray) -> None:
        self.name = name
        self._scores = np.asarray(scores, dtype=np.float32)
        self._i = 0

    def score(self, observed: list[int]) -> np.ndarray:
        if self._i >= self._scores.shape[0]:
            raise IndexError(
                f"{self.name}: score() called {self._i + 1} times but only "
                f"{self._scores.shape[0]} precomputed rows exist -- call reset() between runs"
            )
        row = self._scores[self._i].copy()
        self._i += 1
        return row

    def reset(self) -> None:
        """Rewind to the first test bundle (required before a second evaluate pass)."""
        self._i = 0
