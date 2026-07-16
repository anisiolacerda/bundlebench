"""SASRec construction + threshold ablation (paper appendix "SASRec construction and threshold").

Trains SASRec once per (catalog, min-size threshold) and decodes it both ways -- one-shot
(top-|G| of a single score vector, the breadth-leaderboard convention) and sequential greedy
construction (DDBC's protocol: append the argmax pick and re-condition) -- then compares both
against co-occurrence with per-example paired Wilcoxon tests. Requires torch.

Usage:
  python scripts/ablation_sasrec_construction.py --dataset youshu --path bundle_item.txt \
      --format edgelist --device cuda --out results/_working/ab_sasrec_youshu.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bundlebench.baselines import fit_baselines
from bundlebench.data import load_completion
from bundlebench.metrics import f1_jaccard
from bundlebench.neural import fit_neural
from bundlebench.protocol import evaluate, summarize
from bundlebench.stats import paired_wilcoxon


def sequential_f1(scorer, data) -> np.ndarray:
    """Per-example set F1 of the sequential greedy construction (scorer.construct path)."""
    out = np.zeros(data.n_test)
    for i, (obs, gt) in enumerate(zip(data.test_observed, data.test_heldout, strict=True)):
        picks = scorer.construct(obs, len(gt))
        out[i] = f1_jaccard(picks, gt)["f1"]
    return out


def run_threshold(args, min_size: int) -> dict:
    data = load_completion(
        args.dataset, args.path, args.format, min_size=min_size, seed=args.seed
    )
    cooc = fit_baselines(data.train, data.n_items)["cooccurrence"]
    sas = fit_neural(
        data.train, data.n_items, seed=args.seed, device=args.device,
        sasrec_set_construction="sequential",
    )["sasrec"]
    acc = evaluate(data, [cooc, sas])
    means = summarize(acc)
    seq_f1 = sequential_f1(sas, data)
    return {
        "min_size": min_size,
        "n_items": data.n_items,
        "n_test": data.n_test,
        "n_train_bundles": len(data.train),
        "f1": {
            "cooccurrence": means["cooccurrence"]["f1"],
            "sasrec_oneshot": means["sasrec"]["f1"],
            "sasrec_sequential": float(np.mean(seq_f1)),
        },
        "tests": {
            "cooc_gt_sequential": paired_wilcoxon(
                list(acc["cooccurrence"]["f1"]), list(seq_f1), alternative="greater"
            ),
            "sequential_gt_oneshot": paired_wilcoxon(
                list(seq_f1), list(acc["sasrec"]["f1"]), alternative="greater"
            ),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--format", default="edgelist", choices=["edgelist", "csv", "steam"])
    ap.add_argument("--thresholds", type=int, nargs="+", default=[4, 2])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = {"dataset": args.dataset, "thresholds": []}
    for min_size in args.thresholds:
        row = run_threshold(args, min_size)
        out["thresholds"].append(row)
        print(f"|B|>={min_size}: {json.dumps(row['f1'])}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
