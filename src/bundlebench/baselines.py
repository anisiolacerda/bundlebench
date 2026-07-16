"""Feature-free reference baselines.

Every baseline exposes the same interface as any other method in the suite: ``.score(observed)``
returns
a full-catalog score vector (shape ``(n_items,)``) from the observed seed items, fit on training
bundles
only (no test leakage, no item content). The four baselines:

* :class:`Popularity`   -- train item frequency (a popularity floor; seed-independent).
* :class:`CoOccurrence` -- item--item co-occurrence over training bundles, seed-summed. The robust
SOTA.
* :class:`PPMISVDCF`    -- a PPMI-SVD collaborative-filtering item embedding (item2vec-style),
seed-meaned.
* :class:`ItemKNN`      -- L2-normalised co-occurrence, seed-summed (a cosine item-kNN).

:func:`fit_baselines` returns all four, fit on the same training bundles.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.decomposition import TruncatedSVD


def cooc_matrix(bundles: list[list[int]], n_items: int) -> csr_matrix:
    """Symmetric item--item co-occurrence count matrix over ``bundles`` (diagonal zeroed)."""
    rows, cols = [], []
    for items in bundles:
        a = np.unique(np.asarray(items, dtype=np.int64))
        a = a[(a >= 0) & (a < n_items)]
        rows.append(np.repeat(a, len(a)))
        cols.append(np.tile(a, len(a)))
    r, c = np.concatenate(rows), np.concatenate(cols)
    m = coo_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n_items, n_items)).tocsr()
    m.setdiag(0)
    m.eliminate_zeros()
    return m


def ppmi_svd(co: csr_matrix, dim: int) -> np.ndarray:
    """Row-unit-normalised PPMI-SVD item embeddings (item2vec-style) from a co-occurrence matrix."""
    total = co.sum()
    rowsum = np.asarray(co.sum(axis=1)).ravel() + 1e-9
    cx = co.tocoo()
    pmi = np.log((cx.data * total) / (rowsum[cx.row] * rowsum[cx.col]) + 1e-12)
    pmi = np.maximum(pmi, 0.0)
    ppmi = coo_matrix((pmi, (cx.row, cx.col)), shape=co.shape).tocsr()
    d = min(dim, min(co.shape) - 1)
    u = TruncatedSVD(n_components=d, random_state=0).fit_transform(ppmi)
    return (u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)).astype(np.float32)


def l2norm_rows(m: csr_matrix) -> csr_matrix:
    """Row-L2-normalise a sparse matrix (so a row dot product is a cosine)."""
    nrm = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel()) + 1e-9
    return csr_matrix(m.multiply(1.0 / nrm[:, None]))


class Popularity:
    name = "popularity"

    def __init__(self, co: csr_matrix) -> None:
        self._pop = np.asarray(co.sum(axis=0)).ravel().astype(np.float32)

    def score(self, observed: list[int]) -> np.ndarray:
        return self._pop


class CoOccurrence:
    name = "cooccurrence"

    def __init__(self, co: csr_matrix) -> None:
        self._co = co

    def score(self, observed: list[int]) -> np.ndarray:
        return np.asarray(self._co[np.asarray(observed, dtype=np.int64)].sum(axis=0)).ravel()


class PPMISVDCF:
    name = "ppmi_svd_cf"

    def __init__(self, emb: np.ndarray) -> None:
        self._emb = emb

    def score(self, observed: list[int]) -> np.ndarray:
        q = self._emb[np.asarray(observed, dtype=np.int64)].mean(axis=0)
        return self._emb @ q


class ItemKNN:
    name = "item_knn"

    def __init__(self, con: csr_matrix) -> None:
        self._con = con

    def score(self, observed: list[int]) -> np.ndarray:
        q = np.asarray(self._con[np.asarray(observed, dtype=np.int64)].sum(axis=0)).ravel()
        return self._con @ q


def fit_baselines(
    train: list[list[int]], n_items: int, *, svd_dim: int = 64,
) -> dict[str, object]:
    """Fit all four feature-free baselines on the training bundles; returns ``{name: baseline}``."""
    co = cooc_matrix(train, n_items)
    return {
        "popularity": Popularity(co),
        "cooccurrence": CoOccurrence(co),
        "ppmi_svd_cf": PPMISVDCF(ppmi_svd(co, svd_dim)),
        "item_knn": ItemKNN(l2norm_rows(co)),
    }
