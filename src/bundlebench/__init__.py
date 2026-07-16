"""BundleBench: a full-catalog benchmark and evaluation suite for bundle completion.

BundleBench scores bundle-completion methods against the *whole* catalog (no negative
sampling), the protocol a deployed system actually faces. Submodules:

- ``bundlebench.data``        -- dataset loaders + the fixed observe-half completion split
- ``bundlebench.metrics``     -- DDBC's set metrics (F1/Jaccard/OAS) + full-catalog ranking metrics
- ``bundlebench.stats``       -- paired significance (Wilcoxon, bootstrap CI, Bonferroni)
- ``bundlebench.baselines``   -- feature-free baselines (popularity, co-occurrence, CF, item-kNN)
- ``bundlebench.rerank``      -- the retrieve-then-rerank baseline and its ablation arms
- ``bundlebench.ddbc``        -- the DDBC generative-decode adapter (full-catalog re-scoring)
- ``bundlebench.neural``      -- learned baselines (SASRec, ID-only SetCompleter); needs torch
- ``bundlebench.protocol``    -- the full-catalog Protocol-B evaluation loop (Algorithm 1)
- ``bundlebench.diagnostics`` -- the four reusable protocol diagnostics
- ``bundlebench.leaderboard`` -- run the leaderboard for a dataset (CLI: ``python -m bundlebench``)

Heavy/optional dependencies (torch) are imported lazily inside ``bundlebench.neural`` so the
feature-free core works without them. See ``README.md`` for the reproduce-the-tables commands.
"""
from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
