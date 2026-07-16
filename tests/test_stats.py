"""Paired significance utilities."""
from __future__ import annotations

from bundlebench.stats import bonferroni, bootstrap_ci, paired_wilcoxon


def test_paired_wilcoxon_detects_a_greater():
    a = [0.5, 0.6, 0.7, 0.8, 0.9, 0.55, 0.65]
    b = [0.1, 0.2, 0.3, 0.4, 0.5, 0.15, 0.25]
    r = paired_wilcoxon(a, b, alternative="greater")
    assert r["p_value"] < 0.05 and r["median_diff"] > 0 and r["n"] == len(a)


def test_paired_wilcoxon_no_difference():
    r = paired_wilcoxon([0.3, 0.3], [0.3, 0.3], alternative="greater")
    assert r["n"] == 0 and r["p_value"] == 1.0


def test_bonferroni_caps_at_one():
    assert bonferroni([0.4, 0.01], m=3) == [1.0, 0.03]


def test_bootstrap_ci_brackets_mean():
    lo, hi = bootstrap_ci([1.0, 1.0, 1.0, 1.0], seed=0)
    assert lo == 1.0 and hi == 1.0
