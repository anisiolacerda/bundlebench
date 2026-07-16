"""Retrieve-then-rerank reference baseline (the paper's Finding 5 / contribution C3).

Co-occurrence retrieves each seed's top-M candidates (its full-catalog recall is the hard part);
a fitted linear combiner over per-candidate features ``[co-occurrence, embedding-similarity,
log-popularity]`` reorders those candidates (precision). Items beyond the top-M keep their
retrieval order strictly below the reranked block, so the scorer still emits a full-catalog score
vector -- the same contract as every other method in the suite.

The embedding source is an ablation axis (Appendix "Reranker component ablation" in the paper):

* ``"cf"``      -- PPMI-SVD collaborative-filtering item vectors (the published arm).
* ``"random"``  -- random unit vectors: the scaffold control. That this arm also beats raw
  co-occurrence is the paper's evidence that the popularity-aware scaffold, not the learned
  embedding, carries most of the gain.
* ``"content"`` -- caller-supplied content embeddings (MiniLM sentence embeddings in the paper);
  pass them via ``item_emb``. Content similarity is *not* complementarity: this arm only ties
  co-occurrence.

The combiner is fit on pools built from *training* bundles only (observe-half seeds, one held-out
positive, uniform negatives) and evaluated on test -- no leakage. Numpy-only; deterministic in
``seed``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .baselines import cooc_matrix, ppmi_svd

EMB_SOURCES = ("cf", "random", "content")
FEATURE_NAMES = ("cooccurrence", "embedding_similarity", "log_popularity")


@dataclass
class Combiner:
    """A fitted linear combiner: ``((feats - mu) / sd) @ w`` (the bias is irrelevant to ranking)."""

    w: np.ndarray
    b: float
    mu: np.ndarray
    sd: np.ndarray

    def fuse(self, feats: np.ndarray) -> np.ndarray:
        """Apply to a ``(..., n_features)`` array; returns ``(...,)`` fused scores."""
        return ((feats - self.mu) / self.sd) @ self.w


def fit_combiner(
    feat_pos: np.ndarray, feat_neg: np.ndarray, *, epochs: int = 200, lr: float = 0.05,
) -> Combiner:
    """Logistic combiner separating ground-truth candidates from pool negatives.

    Features are z-scored (std floored); positives are upweighted by ``n_neg / n_pos`` since each
    pool carries one ground truth among ``rho - 1`` negatives. Full-batch gradient descent from a
    zero init, so the fit is deterministic. The learned ``w`` is interpretable: it shows how much
    each signal (co-occurrence / embedding / popularity) the reranker actually uses -- the
    fusion-weight evidence behind the paper's scaffold-vs-embedding decomposition.
    """
    feats = np.vstack([feat_pos, feat_neg]).astype(np.float64)
    mu = feats.mean(axis=0)
    sd = feats.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    x = (feats - mu) / sd
    y = np.concatenate([np.ones(len(feat_pos)), np.zeros(len(feat_neg))])
    sample_w = np.where(y > 0.5, len(feat_neg) / max(1, len(feat_pos)), 1.0)
    sample_w = sample_w / sample_w.sum()
    w = np.zeros(x.shape[1])
    b = 0.0
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-(x @ w + b)))
        err = (p - y) * sample_w
        w -= lr * (x.T @ err)
        b -= lr * float(err.sum())
    return Combiner(w=w, b=b, mu=mu, sd=sd)


class RetrieveRerank:
    """Retrieve-then-rerank as a Protocol-B scorer (``score(observed) -> (n_items,)``)."""

    def __init__(
        self, co: csr_matrix, item_emb: np.ndarray, logpop: np.ndarray, combiner: Combiner,
        *, top_m: int = 50, retrieval: str = "cooc", name: str = "retrieve_rerank",
    ) -> None:
        if retrieval not in ("cooc", "pop"):
            raise ValueError(f"retrieval must be 'cooc' or 'pop', got {retrieval!r}")
        self.name = name
        self._co = co
        self._emb = item_emb  # row-unit-normalised
        self._logpop = logpop.astype(np.float64)
        self._combiner = combiner
        self._top_m = int(top_m)
        self._retrieval = retrieval
        self._pop = np.asarray(co.sum(axis=0)).ravel().astype(np.float64)

    def _features(self, observed: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Full-catalog ``(cooc_scores, feature_matrix (n_items, 3))`` for one seed."""
        obs = np.asarray(observed, dtype=np.int64)
        cooc = np.asarray(self._co[obs].sum(axis=0)).ravel().astype(np.float64)
        q = self._emb[obs].mean(axis=0)
        q = q / (np.linalg.norm(q) + 1e-9)
        sim = (self._emb @ q).astype(np.float64)
        return cooc, np.stack([cooc, sim, self._logpop], axis=-1)

    def score(self, observed: list[int]) -> np.ndarray:
        cooc, feats = self._features(observed)
        retrieval = cooc if self._retrieval == "cooc" else self._pop
        fused = self._combiner.fuse(feats)
        m = min(self._top_m, retrieval.shape[0])
        top = np.argpartition(-retrieval, m - 1)[:m]
        # Reranked block strictly above everything else; the tail keeps retrieval order.
        offset = float(fused.max() - fused.min()) + 1.0
        out = retrieval / (retrieval.max() + 1e-9) - 1.0 - offset
        out[top] = fused[top] + offset
        return out.astype(np.float32)


def _train_pools(
    train: list[list[int]], rng: np.random.Generator, *, n_items: int, rho: int, limit: int,
) -> tuple[list[list[int]], np.ndarray, np.ndarray]:
    """Observe-half pools from training bundles: (seeds, gt item per pool, pool ids (n, rho))."""
    seeds: list[list[int]] = []
    gts: list[int] = []
    usable = [b for b in train if len(b) >= 3]
    order = rng.permutation(len(usable))[:limit]
    for i in order:
        arr = np.array(usable[int(i)])
        rng.shuffle(arr)
        k = max(1, len(arr) // 2)
        seeds.append(arr[:k].tolist())
        gts.append(int(arr[k]))  # one held-out positive per pool
    pools = np.zeros((len(seeds), rho), dtype=np.int64)
    for i, g in enumerate(gts):
        negs = rng.integers(0, n_items, size=rho - 1)
        negs = np.where(negs == g, (negs + 1) % n_items, negs)
        pools[i, 0] = g
        pools[i, 1:] = negs
    return seeds, np.asarray(gts, dtype=np.int64), pools


def fit_retrieve_rerank(
    train: list[list[int]], n_items: int, *, emb_source: str = "cf",
    item_emb: np.ndarray | None = None, svd_dim: int = 64, top_m: int = 50, rho: int = 100,
    n_pools: int = 20000, seed: int = 0, retrieval: str = "cooc", epochs: int = 200,
) -> RetrieveRerank:
    """Fit the full retrieve-then-rerank pipeline on training bundles only.

    ``emb_source`` selects the embedding arm (``"cf"`` computes PPMI-SVD at rank ``svd_dim``;
    ``"random"`` draws random unit vectors; ``"content"`` requires ``item_emb``). ``retrieval``
    selects the candidate source (``"cooc"`` default; ``"pop"`` is the ablation arm showing
    co-occurrence candidates are load-bearing).
    """
    if emb_source not in EMB_SOURCES:
        raise ValueError(f"emb_source must be one of {EMB_SOURCES}, got {emb_source!r}")
    rng = np.random.default_rng(seed)
    co = cooc_matrix(train, n_items)
    if emb_source == "content":
        if item_emb is None:
            raise ValueError("emb_source='content' requires item_emb (e.g. MiniLM embeddings)")
        emb = np.asarray(item_emb, dtype=np.float32)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    elif emb_source == "random":
        emb = rng.standard_normal((n_items, svd_dim)).astype(np.float32)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    else:
        emb = ppmi_svd(co, svd_dim)
    freq = np.asarray(co.sum(axis=0)).ravel()
    logpop = np.log1p(freq)

    seeds, gts, pools = _train_pools(train, rng, n_items=n_items, rho=rho, limit=n_pools)
    n = len(seeds)
    feats = np.zeros((n, rho, len(FEATURE_NAMES)), dtype=np.float64)
    for i, s in enumerate(seeds):
        obs = np.asarray(s, dtype=np.int64)
        cooc_row = np.asarray(co[obs].sum(axis=0)).ravel()
        q = emb[obs].mean(axis=0)
        q = q / (np.linalg.norm(q) + 1e-9)
        ids = pools[i]
        feats[i, :, 0] = cooc_row[ids]
        feats[i, :, 1] = emb[ids] @ q
        feats[i, :, 2] = logpop[ids]
    is_gt = np.zeros((n, rho), dtype=bool)
    is_gt[:, 0] = True
    combiner = fit_combiner(feats[is_gt], feats[~is_gt], epochs=epochs)
    name = "retrieve_rerank" if emb_source == "cf" else f"retrieve_rerank_{emb_source}"
    return RetrieveRerank(co, emb, logpop, combiner, top_m=top_m, retrieval=retrieval, name=name)
