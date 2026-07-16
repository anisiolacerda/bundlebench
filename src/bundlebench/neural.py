"""Learned reference baselines as full-catalog scorers (require torch).

:func:`fit_neural` trains DDBC's two learned baseline families on the training bundles and returns
them as :class:`~bundlebench.protocol`-compatible scorers:

* ``sasrec``       -- the sequential family (next-item Transformer).
* ``setcompleter`` -- the non-sequential family, run **ID-only** (item embeddings learned from
  scratch), since the breadth catalogs carry no content features.

torch is imported lazily inside the functions, so the feature-free core does not depend on it. The
defaults match the runs the paper's breadth leaderboard is built from.

SASRec set-construction modes
------------------------------
``set_construction="oneshot"`` (default)
    The full-catalog score vector is produced from the seed prefix alone.  The top-*k* items
    (by score) are returned as the predicted set.  This is the mode used for the paper's Table 3
    breadth leaderboard.

``set_construction="sequential"``
    Implements the DDBC sequential-construction protocol described in the paper's Methods section
    for Table 2: starting from the seed the model autoregressively picks argmax pi(i|s_j), appends
    the pick to the conditioning sequence, then picks the next item.  The predicted set is built
    one item at a time, so each pick conditions on all previous picks.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

_SetConstruction = Literal["oneshot", "sequential"]


class SASRecScorer:
    """Wrap a trained SASRec model as a ``score(observed) -> full-catalog vector`` scorer.

    Args:
        model: Trained :class:`~bundlebench.models.sasrec.SASRec` instance.
        n_items: Total catalog size (determines the output vector length).
        device: Torch device string (e.g. ``"cpu"``, ``"cuda"``).
        set_construction: ``"oneshot"`` (default) returns a flat score vector consumed by the
            ranking harness; ``"sequential"`` triggers the autoregressive greedy construction
            path (see :func:`~bundlebench.models.sasrec.sasrec_construct`).  The protocol
            harness always calls :meth:`score`; the ``"sequential"`` mode requires it to also
            call :meth:`construct` for set metrics, which the harness does when it detects a
            scorer with that attribute.
    """

    name = "sasrec"

    def __init__(
        self,
        model,
        n_items: int,
        device: str = "cpu",
        set_construction: _SetConstruction = "oneshot",
    ) -> None:
        if set_construction not in ("oneshot", "sequential"):
            raise ValueError(
                f"set_construction must be 'oneshot' or 'sequential', got {set_construction!r}"
            )
        self._model = model
        self._n_items = n_items
        self._device = device
        self.set_construction = set_construction

    def score(self, observed: list[int]) -> np.ndarray:
        """Return a full-catalog score vector (n_items,) for the given seed."""
        from .models.sasrec import sasrec_full_scores

        return sasrec_full_scores(self._model, list(observed), self._n_items, device=self._device)

    def construct(self, observed: list[int], n_pick: int) -> list[int]:
        """Autoregressively pick *n_pick* items not in *observed* (sequential mode only).

        Each pick conditions on the seed plus all previously picked items.  Items already in
        *observed* are masked to -inf at every step so they are never selected.

        Args:
            observed: Seed item ids (the partial bundle).
            n_pick: Number of items to add (equals the ground-truth set cardinality).

        Returns:
            Ordered list of *n_pick* distinct item ids, none from *observed*.
        """
        from .models.sasrec import sasrec_construct

        return sasrec_construct(self._model, list(observed), n_pick, device=self._device)


class SetCompleterScorer:
    """Wrap a trained ID-only SetCompleter as a scorer (item keys precomputed once for speed)."""

    name = "setcompleter"

    def __init__(self, model, n_items: int, item_keys) -> None:
        self._model = model
        self._n_items = n_items
        self._keys = item_keys

    def score(self, observed: list[int]) -> np.ndarray:
        from .models.setcompleter import setcompleter_full_scores

        return setcompleter_full_scores(
            self._model, list(observed), self._n_items, item_keys=self._keys
        )


def fit_neural(
    train: list[list[int]], n_items: int, *, seed: int = 0, device: str = "cpu",
    sasrec_epochs: int = 25, sasrec_hidden: int = 64, sasrec_maxlen: int = 50,
    sasrec_batch: int = 256, sasrec_negs: int = 10, setc_epochs: int = 30, setc_hidden: int = 128,
    setc_dim: int = 128, setc_lr: float = 1e-3, setc_batch: int = 256, setc_negs: int = 10,
    verbose: bool = False,
    sasrec_set_construction: _SetConstruction = "oneshot",
) -> dict[str, object]:
    """Train SASRec and the ID-only SetCompleter on ``train``; return ``{name: scorer}``.

    Args:
        train: Training bundles as lists of item ids.
        n_items: Total catalog size.
        seed: Random seed for reproducibility.
        device: Torch device (e.g. ``"cpu"``, ``"cuda"``).
        sasrec_epochs: Training epochs for SASRec.
        sasrec_hidden: Hidden dimension for SASRec.
        sasrec_maxlen: Maximum sequence length for SASRec.
        sasrec_batch: Batch size for SASRec training.
        sasrec_negs: Number of negatives per positive for SASRec.
        setc_epochs: Training epochs for SetCompleter.
        setc_hidden: Hidden dimension for SetCompleter.
        setc_dim: Item feature dimension for SetCompleter (random init).
        setc_lr: Learning rate for SetCompleter.
        setc_batch: Batch size for SetCompleter training.
        setc_negs: Number of negatives per positive for SetCompleter.
        verbose: Print per-epoch loss.
        sasrec_set_construction: ``"oneshot"`` (default, matches Table 3) or ``"sequential"``
            (matches the Methods description for Table 2).  See module docstring for details.

    Returns:
        Dict mapping scorer name to scorer instance.  Keys are ``"sasrec"`` and
        ``"setcompleter"``.
    """
    from .models.sasrec import train_sasrec
    from .models.setcompleter import train_set_completer

    sas = train_sasrec(
        train, n_items, hidden=sasrec_hidden, max_len=sasrec_maxlen, epochs=sasrec_epochs,
        batch_size=sasrec_batch, n_negatives=sasrec_negs, device=device, seed=seed, verbose=verbose,
    )
    feat_rng = np.random.default_rng(seed)
    feats0 = (feat_rng.standard_normal((n_items, setc_dim)) * 0.1).astype(np.float32)
    setc = train_set_completer(
        train, feats0, hidden=setc_hidden, epochs=setc_epochs, lr=setc_lr, n_negatives=setc_negs,
        batch_size=setc_batch, finetune_feats=True, device=device, seed=seed, verbose=verbose,
    )
    setc_keys = setc.item_keys().detach()
    return {
        "sasrec": SASRecScorer(sas, n_items, device, set_construction=sasrec_set_construction),
        "setcompleter": SetCompleterScorer(setc, n_items, setc_keys),
    }
