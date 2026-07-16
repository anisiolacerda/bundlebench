"""Dataset loaders and the fixed observe-half completion split.

A *bundle* is a set of catalog items. BundleBench re-casts bundle datasets as a **completion** task:
observe half of each held-out bundle and predict the rest, ranked against the whole catalog. Three
raw
formats are supported (matching the public releases):

* ``edgelist`` -- ``bundle_id <whitespace> item_id`` per line (Youshu, NetEase, iFashion canonical
files)
* ``csv``      -- ``bundle_id,item_id`` with a header row (BundleRec)
* ``steam``    -- newline-delimited python-repr bundle dicts, each with ``items: [{item_id}]``
(Steam)

:func:`load_completion` ties a loader, contiguous re-indexing, and the deterministic split together.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Bundle = list[int]
Format = str  # "edgelist" | "csv" | "steam"


def load_edgelist(path: str | Path) -> list[Bundle]:
    """``bundle_id <whitespace> item_id`` per line. Returns bundles as raw-item-id lists."""
    groups: dict[int, Bundle] = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        groups.setdefault(int(parts[0]), []).append(int(parts[1]))
    return list(groups.values())


def load_csv_edgelist(path: str | Path) -> list[Bundle]:
    """``bundle_id,item_id`` CSV with a header row; non-numeric rows (e.g. the header) are
    skipped."""
    groups: dict[int, Bundle] = {}
    for line in Path(path).read_text().splitlines()[1:]:
        parts = line.split(",")
        if len(parts) < 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
            continue
        groups.setdefault(int(parts[0]), []).append(int(parts[1]))
    return list(groups.values())


def load_steam(path: str | Path) -> list[Bundle]:
    """Newline-delimited python-repr bundle dicts; each has ``items: [{item_id}]``."""
    bundles: list[Bundle] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        d = ast.literal_eval(line)
        ids = [str(it.get("item_id", "")).strip() for it in d["items"]]
        bundles.append([int(v) for v in ids if v.isdigit()])
    return bundles


LOADERS = {"edgelist": load_edgelist, "csv": load_csv_edgelist, "steam": load_steam}


def reindex(bundles: list[Bundle]) -> tuple[list[Bundle], int]:
    """Map raw item ids to a contiguous ``0..N-1`` space (deduping within each bundle, keeping
    order)."""
    vocab: dict[int, int] = {}
    out: list[Bundle] = []
    for b in bundles:
        out.append([vocab.setdefault(i, len(vocab)) for i in dict.fromkeys(b)])
    return out, len(vocab)


def completion_split(
    bundles: list[Bundle], *, min_size: int = 4, test_frac: float = 0.1,
    test_limit: int = 2000, seed: int = 0, val_frac: float = 0.0,
) -> tuple[list[Bundle], list[Bundle], list[Bundle], list[Bundle], list[Bundle]]:
    """Deterministic train / (observed, held-out) test split, with optional validation split.

    Bundles with ``>= min_size`` items are usable; a ``seed``-shuffled ``test_frac`` (capped at
    ``test_limit``) become test bundles, each split in half (``ceil(|B|/2)`` observed, the rest
    held-out).

    When ``val_frac > 0``, an additional validation set is carved from the *train* side using a
    separate seeded RNG (``seed + 1``).  This seed offset is documented here so it can never
    collide with the test-selection RNG (``seed``).  Val bundles are split observe-half exactly
    like test bundles and are removed from train so no training co-occurrence leaks through them.

    Returns ``(train_bundles, test_observed, test_heldout, val_observed, val_heldout)``.
    When ``val_frac == 0`` the last two lists are empty.
    """
    rng = np.random.default_rng(seed)
    usable = [b for b in bundles if len(b) >= min_size]
    order = rng.permutation(len(usable))
    n_test = min(int(len(usable) * test_frac), test_limit)
    test_idx = set(order[:n_test].tolist())
    train: list[Bundle] = []
    te_in: list[Bundle] = []
    te_gt: list[Bundle] = []
    for i, b in enumerate(usable):
        if i in test_idx:
            arr = np.array(b)
            rng.shuffle(arr)
            k = len(arr) // 2
            te_in.append(arr[:k].tolist())
            te_gt.append(arr[k:].tolist())
        else:
            train.append(b)

    # --- optional validation split (carved from train, seeded independently) ---
    val_in: list[Bundle] = []
    val_gt: list[Bundle] = []
    if val_frac > 0.0:
        # seed+1: documented convention; guaranteed distinct from the test-selection RNG above.
        val_rng = np.random.default_rng(seed + 1)
        n_val = round(val_frac * len(usable))
        n_val = min(n_val, len(train))  # cannot exceed the available train pool
        val_order = val_rng.permutation(len(train))
        val_idx = set(val_order[:n_val].tolist())
        new_train: list[Bundle] = []
        for i, b in enumerate(train):
            if i in val_idx:
                arr = np.array(b)
                val_rng.shuffle(arr)
                k = len(arr) // 2
                val_in.append(arr[:k].tolist())
                val_gt.append(arr[k:].tolist())
            else:
                new_train.append(b)
        train = new_train

    return train, te_in, te_gt, val_in, val_gt


@dataclass
class CompletionData:
    """A loaded completion benchmark: train bundles, test (observed, held-out) pairs, catalog
    size.

    ``val_observed`` and ``val_heldout`` are populated only when ``val_frac > 0`` is passed to
    :func:`completion_split` or :func:`load_completion`.  They default to empty lists so existing
    consumers that do not request a validation split are unaffected.
    """

    name: str
    n_items: int
    train: list[Bundle]
    test_observed: list[Bundle]
    test_heldout: list[Bundle]
    val_observed: list[Bundle] = None  # type: ignore[assignment]
    val_heldout: list[Bundle] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.val_observed is None:
            self.val_observed = []
        if self.val_heldout is None:
            self.val_heldout = []

    @property
    def n_test(self) -> int:
        return len(self.test_observed)

    @property
    def n_val(self) -> int:
        return len(self.val_observed)


def load_completion(
    name: str, path: str | Path, fmt: Format, *, min_size: int = 4, test_frac: float = 0.1,
    test_limit: int = 2000, seed: int = 0, val_frac: float = 0.0,
) -> CompletionData:
    """Load a raw bundle file, re-index to a contiguous catalog, and build the completion split.

    Pass ``val_frac > 0`` to carve a validation set from the train side (see
    :func:`completion_split` for the seed convention).
    """
    if fmt not in LOADERS:
        raise ValueError(f"unknown format {fmt!r}; expected one of {sorted(LOADERS)}")
    raw = LOADERS[fmt](path)
    bundles, n_items = reindex(raw)
    train, te_in, te_gt, va_in, va_gt = completion_split(
        bundles, min_size=min_size, test_frac=test_frac, test_limit=test_limit, seed=seed,
        val_frac=val_frac,
    )
    return CompletionData(name, n_items, train, te_in, te_gt, val_observed=va_in,
                          val_heldout=va_gt)
