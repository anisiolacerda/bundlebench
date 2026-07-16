"""Learned reference models for BundleBench (require torch).

These are the two learned baseline *families* DDBC compares against, re-homed as full-catalog
scorers:
:mod:`bundlebench.models.sasrec` (sequential) and :mod:`bundlebench.models.setcompleter`
(non-sequential one-shot set completion). Both are imported lazily by :mod:`bundlebench.neural`.
"""
from __future__ import annotations
