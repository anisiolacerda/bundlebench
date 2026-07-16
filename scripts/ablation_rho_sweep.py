"""Shortlist-size (rho) inflation sweep (paper appendix "Shortlist-size inflation sweep").

For each feature-free baseline, computes the same-convention per-item inflation: shortlist
per-item hit@1 at each rho divided by full-catalog per-item top-1 (which equals the shortlist
number at rho=full by construction). Reproduces diagnostic (1) as a sweep: inflation grows
monotonically as the pool shrinks and is largest for the weakest methods.

Usage:
  python scripts/ablation_rho_sweep.py --dataset youshu --path bundle_item.txt \
      --format edgelist --out results/_working/ab1_rho_youshu.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bundlebench.baselines import fit_baselines
from bundlebench.data import load_completion
from bundlebench.diagnostics import shortlist_hit_at_1

RHOS = (5, 10, 20, 50, 100, 500)


def per_item_top1(scorer, data) -> float:
    """Fraction of held-out items that are the method's global top-1 pick (full-catalog rho)."""
    hits, total = 0, 0
    for obs, gt in zip(data.test_observed, data.test_heldout, strict=True):
        s = np.asarray(scorer.score(obs), dtype=np.float64).ravel()
        o = np.asarray(obs, dtype=np.int64)
        s[o[o < data.n_items]] = -np.inf
        top1 = int(np.argmax(s))
        hits += sum(1 for g in gt if int(g) == top1)
        total += len(gt)
    return hits / total if total else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--format", default="edgelist", choices=["edgelist", "csv", "steam"])
    ap.add_argument("--min-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = load_completion(
        args.dataset, args.path, args.format, min_size=args.min_size, seed=args.seed
    )
    baselines = fit_baselines(data.train, data.n_items)
    out: dict = {"dataset": args.dataset, "n_items": data.n_items, "n_test": data.n_test,
                 "rhos": list(RHOS), "methods": {}}
    for name, scorer in baselines.items():
        full = per_item_top1(scorer, data)
        rows = {}
        for rho in RHOS:
            sl = shortlist_hit_at_1(scorer, data, rho=rho, seed=args.seed)
            rows[str(rho)] = {
                "shortlist_hit@1": sl,
                "inflation": sl / full if full > 0 else float("inf"),
            }
        out["methods"][name] = {"full_catalog_per_item_top1": full, "by_rho": rows}
        print(f"{name}: full={full:.4f} "
              f"rho=100 inflation={rows['100']['inflation']:.1f}x", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
