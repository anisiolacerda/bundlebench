"""Baselines + end-to-end leaderboard on a synthetic co-occurrence-structured dataset."""
from __future__ import annotations

from pathlib import Path

import pytest

from bundlebench.baselines import fit_baselines
from bundlebench.data import CompletionData
from bundlebench.leaderboard import best_method, run_leaderboard
from bundlebench.protocol import evaluate, summarize


def _paired_world():
    """Item k always co-occurs with k+50: a clean complementarity signal co-occurrence should
    learn."""
    train = [[k, k + 50] for k in range(50)] * 20
    test_obs = [[k] for k in range(10)]
    test_gt = [[k + 50] for k in range(10)]
    return CompletionData("toy", 100, train, test_obs, test_gt)


def test_cooccurrence_learns_complement_and_leads():
    data = _paired_world()
    scorers = list(fit_baselines(data.train, data.n_items, svd_dim=8).values())
    means = summarize(evaluate(data, scorers))
    # co-occurrence should perfectly recover the paired complement and beat popularity
    assert means["cooccurrence"]["hit@1"] == 1.0
    assert means["cooccurrence"]["f1"] > means["popularity"]["f1"]


def test_run_leaderboard_structure_and_winner(tmp_path):
    p = tmp_path / "edges.txt"
    lines = []
    for bundle_id, k in enumerate([x for x in range(50)] * 20):
        lines.append(f"{bundle_id}\t{k}")
        lines.append(f"{bundle_id}\t{k + 50}")
    p.write_text("\n".join(lines))
    res = run_leaderboard(
        "toy", str(p), "edgelist", min_size=2, test_frac=0.2, test_limit=100, seed=0
    )
    assert set(res) == {"dataset", "n_items", "n_test", "split", "means", "vs_cooc"}
    assert "cooccurrence" in res["means"] and res["n_items"] == 100
    assert best_method(res, "f1") in {"cooccurrence", "item_knn"}  # a co-occurrence method wins
    # vs_cooc holds a paired test of co-occ against each other method
    assert "cooc_gt_popularity" in res["vs_cooc"]


# ---------------------------------------------------------------------------
# Validation split CLI / leaderboard integration tests
# ---------------------------------------------------------------------------

def _write_edgelist(path: Path, n_bundles: int = 50, bundle_size: int = 6) -> None:
    """Write a synthetic edgelist: bundle_id item_id, items are unique per bundle."""
    lines = []
    for bid in range(n_bundles):
        for offset in range(bundle_size):
            lines.append(f"{bid}\t{bid * bundle_size + offset}")
    path.write_text("\n".join(lines))


def test_val_split_leaderboard_structure(tmp_path):
    """run_leaderboard with val_frac > 0, split='val' returns valid structure on val split."""
    p = tmp_path / "edges.txt"
    _write_edgelist(p, n_bundles=50, bundle_size=6)
    res = run_leaderboard(
        "toy", str(p), "edgelist", min_size=4, test_frac=0.1, test_limit=100, seed=0,
        svd_dim=4, val_frac=0.1, split="val",
    )
    assert res["split"] == "val"
    assert res["n_test"] > 0, "val set should be non-empty"
    assert "cooccurrence" in res["means"]
    assert set(res) >= {"dataset", "n_items", "n_test", "split", "means", "vs_cooc"}


def test_default_split_unchanged(tmp_path):
    """Default (val_frac=0, split='test') returns same structure as before, with split='test'."""
    p = tmp_path / "edges.txt"
    _write_edgelist(p, n_bundles=50, bundle_size=6)
    res = run_leaderboard(
        "toy", str(p), "edgelist", min_size=4, test_frac=0.1, test_limit=100, seed=0, svd_dim=4,
    )
    assert res["split"] == "test"
    assert res["n_test"] > 0


def test_split_val_without_val_frac_raises(tmp_path):
    """Requesting split='val' without val_frac > 0 must raise ValueError."""
    p = tmp_path / "edges.txt"
    _write_edgelist(p, n_bundles=30, bundle_size=6)
    with pytest.raises(ValueError, match="val_frac"):
        run_leaderboard(
            "toy", str(p), "edgelist", min_size=4, test_frac=0.1, seed=0, svd_dim=4,
            val_frac=0.0, split="val",
        )


def test_cli_val_frac_plumbs_through(tmp_path):
    """--val-frac and --split val flags must flow from CLI to run_leaderboard."""
    from bundlebench.__main__ import main

    p = tmp_path / "edges.txt"
    _write_edgelist(p, n_bundles=50, bundle_size=6)
    out_path = tmp_path / "result.json"
    # Should not raise; result JSON must have split=val.
    main([
        "--dataset", "toy",
        "--path", str(p),
        "--format", "edgelist",
        "--min-size", "4",
        "--test-frac", "0.1",
        "--seed", "0",
        "--svd-dim", "4",
        "--val-frac", "0.1",
        "--split", "val",
        "--out", str(out_path),
    ])
    import json
    result = json.loads(out_path.read_text())
    assert result["split"] == "val"
    assert result["n_test"] > 0


def test_cli_default_behavior_unchanged(tmp_path):
    """Running the CLI with no new flags must produce split='test' in the JSON output."""
    from bundlebench.__main__ import main

    p = tmp_path / "edges.txt"
    _write_edgelist(p, n_bundles=50, bundle_size=6)
    out_path = tmp_path / "result.json"
    main([
        "--dataset", "toy",
        "--path", str(p),
        "--format", "edgelist",
        "--min-size", "4",
        "--test-frac", "0.1",
        "--seed", "0",
        "--svd-dim", "4",
        "--out", str(out_path),
    ])
    import json
    result = json.loads(out_path.read_text())
    assert result["split"] == "test"
