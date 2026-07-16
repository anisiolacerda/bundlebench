"""Loaders, re-indexing, and the completion split."""
from __future__ import annotations

from bundlebench.data import completion_split, load_completion, reindex


def test_reindex_is_contiguous_and_dedups():
    out, n = reindex([[10, 20, 10], [20, 30]])
    assert n == 3
    assert out[0] == [0, 1] and out[1] == [1, 2]  # 10->0,20->1,30->2; dup 10 dropped


def test_completion_split_is_deterministic_and_observes_half():
    bundles = [list(range(i, i + 6)) for i in range(0, 60, 6)]  # 10 bundles of size 6
    a = completion_split(bundles, min_size=4, test_frac=0.5, test_limit=100, seed=0)
    b = completion_split(bundles, min_size=4, test_frac=0.5, test_limit=100, seed=0)
    assert a[1] == b[1] and a[2] == b[2]  # same seed -> same split
    for obs, gt in zip(a[1], a[2], strict=True):
        assert len(obs) == 3 and len(gt) == 3 and not (set(obs) & set(gt))


def test_min_size_filters_small_bundles():
    bundles = [[0, 1], [2, 3, 4, 5]]  # only the second is usable at min_size=4
    train, te_in, _, _va_in, _va_gt = completion_split(
        bundles, min_size=4, test_frac=1.0, test_limit=100, seed=0
    )
    assert len(te_in) + len(train) == 1


def test_load_completion_csv_skips_header(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("bundle ID,item ID\n0,100\n0,200\n0,300\n0,400\n0,500\n")
    data = load_completion("toy", str(p), "csv", min_size=4, test_frac=1.0, test_limit=10, seed=0)
    assert data.n_items == 5 and data.n_test == 1


# ---------------------------------------------------------------------------
# Validation split tests
# ---------------------------------------------------------------------------

def _make_bundles(n: int = 30, size: int = 6) -> list[list[int]]:
    """Synthetic pool: *n* disjoint bundles each with *size* distinct items."""
    return [list(range(i * size, (i + 1) * size)) for i in range(n)]


def test_val_split_determinism():
    """Same seed must produce identical val splits across two calls."""
    bundles = _make_bundles(30)
    a = completion_split(bundles, min_size=4, test_frac=0.1, test_limit=100, seed=7, val_frac=0.1)
    b = completion_split(bundles, min_size=4, test_frac=0.1, test_limit=100, seed=7, val_frac=0.1)
    assert a[3] == b[3] and a[4] == b[4]  # val_observed and val_heldout are identical


def test_val_split_no_leakage():
    """Val bundles must be absent from train co-occurrence; val/test ids must be disjoint."""
    bundles = _make_bundles(30)
    train, te_in, te_gt, va_in, va_gt = completion_split(
        bundles, min_size=4, test_frac=0.1, test_limit=100, seed=3, val_frac=0.2,
    )
    assert len(va_in) > 0, "val set should be non-empty"

    # Reconstruct full val bundles (observed + heldout) and test bundles.
    val_items: set[int] = set()
    for obs, gt in zip(va_in, va_gt, strict=True):
        val_items.update(obs)
        val_items.update(gt)

    test_items: set[int] = set()
    for obs, gt in zip(te_in, te_gt, strict=True):
        test_items.update(obs)
        test_items.update(gt)

    # val bundles must not overlap with test bundles (items are disjoint per construction above)
    assert not (val_items & test_items), "val and test item sets must be disjoint"

    # train must not contain any of the val bundle items
    train_items: set[int] = {item for b in train for item in b}
    assert not (train_items & val_items), "val items must not appear in train"


def test_default_path_unchanged():
    """val_frac=0 (default) must return empty val fields and the same train/test as before."""
    bundles = _make_bundles(20)

    # Call with explicit val_frac=0 (new signature) ...
    train_new, te_in_new, te_gt_new, va_in, va_gt = completion_split(
        bundles, min_size=4, test_frac=0.2, test_limit=100, seed=42, val_frac=0.0,
    )
    # ... and compare with the same call but using val_frac=0.1 to confirm the test split is fixed.
    # The test/train split must be identical regardless of val_frac, because val carving happens
    # AFTER test selection and does not alter the test RNG sequence.
    train_val, te_in_val, te_gt_val, _vi, _vg = completion_split(
        bundles, min_size=4, test_frac=0.2, test_limit=100, seed=42, val_frac=0.1,
    )

    # Test split must be identical with and without val.
    assert te_in_new == te_in_val and te_gt_new == te_gt_val, (
        "test split must be identical regardless of val_frac"
    )

    # val_frac=0 produces empty val fields.
    assert va_in == [] and va_gt == []

    # train without val must be a superset of train with val (val just carved from it).
    train_new_set = {tuple(b) for b in train_new}
    train_val_set = {tuple(b) for b in train_val}
    assert train_val_set.issubset(train_new_set), (
        "train with val should be a strict subset of train without val"
    )


def test_completion_data_default_val_fields():
    """CompletionData constructed without val fields must expose empty lists, not None."""
    from bundlebench.data import CompletionData

    data = CompletionData("toy", 10, [[0, 1]], [[2]], [[3]])
    assert data.val_observed == [] and data.val_heldout == []
    assert data.n_val == 0


def test_val_split_observe_half():
    """Each val bundle must be split observe-half exactly like test bundles."""
    bundles = _make_bundles(20, size=8)
    _train, _te_in, _te_gt, va_in, va_gt = completion_split(
        bundles, min_size=4, test_frac=0.1, test_limit=100, seed=0, val_frac=0.2,
    )
    for obs, gt in zip(va_in, va_gt, strict=True):
        total = len(obs) + len(gt)
        assert total >= 4  # min_size satisfied
        assert len(obs) == total // 2  # observed is the smaller half (floor)
        assert not (set(obs) & set(gt))  # no overlap between observed and heldout
