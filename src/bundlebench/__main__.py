"""Command-line entry point: ``python -m bundlebench --dataset NAME --path FILE --format FMT``.

Runs the full-catalog leaderboard for one dataset and prints per-metric means. Add ``--neural`` to
also
run the learned baselines (SASRec + ID-only SetCompleter; requires torch). ``--out FILE`` writes the
full result JSON (means + paired comparisons).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .leaderboard import format_table, run_leaderboard


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="bundlebench", description="Full-catalog bundle-completion leaderboard (Protocol B)."
    )
    ap.add_argument("--dataset", required=True, help="name for this run (used in output)")
    ap.add_argument("--path", required=True, help="raw bundle file")
    ap.add_argument("--format", default="edgelist", choices=["edgelist", "csv", "steam"])
    ap.add_argument("--min-size", type=int, default=4, help="min bundle size (>=4 keeps |G|>=2)")
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--test-limit", type=int, default=2000)
    ap.add_argument("--svd-dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--neural", action="store_true",
                    help="also run SASRec + ID-only SetCompleter (requires torch)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--metric", default="f1", help="metric for the printed table")
    ap.add_argument("--out", default="", help="write full result JSON here")
    ap.add_argument(
        "--val-frac", type=float, default=0.0,
        help="fraction of eligible bundles to hold out as a validation split (default: 0, no val)",
    )
    ap.add_argument(
        "--split", default="test", choices=["test", "val"],
        help="which split to evaluate and report (default: test); use 'val' with --val-frac > 0 "
             "for hyper-parameter search",
    )
    args = ap.parse_args(argv)

    result = run_leaderboard(
        args.dataset, args.path, args.format, min_size=args.min_size, test_frac=args.test_frac,
        test_limit=args.test_limit, seed=args.seed, svd_dim=args.svd_dim, neural=args.neural,
        neural_kwargs={"device": args.device} if args.neural else None,
        val_frac=args.val_frac, split=args.split,
    )
    print(format_table(result, metric=args.metric))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
