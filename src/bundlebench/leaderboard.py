"""Run the full-catalog leaderboard for one dataset.

Loads the completion split, fits the reference baselines (and optionally the learned models), runs
Protocol B, and reports per-metric means plus the paired-Wilcoxon comparison of every method against
co-occurrence (the reference baseline). The returned dict matches the JSON the paper's tables are
built
from: ``{dataset, n_items, n_test, means, vs_cooc}``.
"""
from __future__ import annotations

import numpy as np

from .baselines import fit_baselines
from .data import CompletionData, load_completion
from .metrics import DEFAULT_KS
from .protocol import evaluate, summarize
from .stats import paired_wilcoxon

#: Metrics on which co-occurrence is paired-tested against every other method.
CMP_METRICS = ("f1", "jaccard", "hit@1", "recall@20")
REFERENCE = "cooccurrence"


def run_leaderboard(
    name: str, path: str, fmt: str, *, min_size: int = 4, test_frac: float = 0.1,
    test_limit: int = 2000, seed: int = 0, svd_dim: int = 64, ks: tuple[int, ...] = DEFAULT_KS,
    neural: bool = False, neural_kwargs: dict | None = None,
    val_frac: float = 0.0, split: str = "test",
) -> dict:
    """Fit the baselines (and optionally the learned models), score full-catalog, and compare.

    With ``neural=True`` the learned families (SASRec + ID-only SetCompleter) are added; this
    imports
    :mod:`bundlebench.neural` lazily (it needs torch). ``neural_kwargs`` is forwarded to
    ``fit_neural``.

    ``val_frac`` (default ``0.0``) carves a validation split from the train side; see
    :func:`bundlebench.data.completion_split` for the seed convention.  ``split`` selects which
    split is evaluated: ``"test"`` (default, canonical) or ``"val"`` (for hyper-parameter search).
    Using ``split="val"`` requires ``val_frac > 0``; the function raises ``ValueError`` otherwise.
    """
    if split not in {"test", "val"}:
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    if split == "val" and val_frac <= 0.0:
        raise ValueError("split='val' requires val_frac > 0")

    data = load_completion(
        name, path, fmt, min_size=min_size, test_frac=test_frac, test_limit=test_limit, seed=seed,
        val_frac=val_frac,
    )
    scorers: list = list(fit_baselines(data.train, data.n_items, svd_dim=svd_dim).values())
    if neural:
        from .neural import fit_neural  # lazy: torch is an optional dependency

        scorers += list(
            fit_neural(data.train, data.n_items, seed=seed, **(neural_kwargs or {})).values()
        )

    if split == "val":
        eval_data = _with_val_as_test(data)
        n_eval = data.n_val
    else:
        eval_data = data
        n_eval = data.n_test

    acc = evaluate(eval_data, scorers, ks=ks)
    means = summarize(acc)
    vs_cooc = {}
    for method in means:
        if method == REFERENCE:
            continue
        vs_cooc[f"cooc_gt_{method}"] = {
            k: paired_wilcoxon(list(acc[REFERENCE][k]), list(acc[method][k]), alternative="greater")
            for k in CMP_METRICS
            if k in acc[REFERENCE] and k in acc[method]
        }
    return {
        "dataset": name,
        "n_items": data.n_items,
        "n_test": n_eval,
        "split": split,
        "means": means,
        "vs_cooc": vs_cooc,
    }


def _with_val_as_test(data: CompletionData) -> CompletionData:
    """Return a shallow copy of *data* with the val split exposed as test fields.

    Baselines were already fitted on ``data.train`` (which excludes val bundles), so scoring is
    unbiased.  The original test fields are replaced by the val fields for the evaluation loop.
    """
    return CompletionData(
        name=data.name,
        n_items=data.n_items,
        train=data.train,
        test_observed=data.val_observed,
        test_heldout=data.val_heldout,
        val_observed=data.val_observed,
        val_heldout=data.val_heldout,
    )


def format_table(result: dict, metric: str = "f1") -> str:
    """One-line-per-method text table of a single metric, best first (for quick CLI inspection)."""
    rows = sorted(
        result["means"].items(), key=lambda kv: kv[1].get(metric, float("nan")), reverse=True
    )
    width = max(len(m) for m, _ in rows)
    out = [f"{result['dataset']} (items={result['n_items']}, test={result['n_test']}) -- {metric}"]
    for m, vals in rows:
        v = vals.get(metric, float("nan"))
        out.append(f"  {m:<{width}}  {v:.4f}")
    return "\n".join(out)


def best_method(result: dict, metric: str = "f1") -> str:
    """Name of the method with the highest mean ``metric``."""
    return max(result["means"], key=lambda m: result["means"][m].get(metric, float("-inf")))


def nanmean(values: list[float]) -> float:
    """Mean ignoring NaNs (small helper for ad-hoc analysis)."""
    return float(np.nanmean(values)) if len(values) else 0.0
