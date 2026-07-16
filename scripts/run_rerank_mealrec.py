"""Reproduce the retrieve-then-rerank result (paper Finding 5, MealRec table).

Fits the retrieve-then-rerank pipeline on the training bundles of a MealRec+ catalog over
``--seeds`` seeds, scores it and raw co-occurrence full-catalog, and reports the two-layer
significance the paper uses: a seed-level consistency check plus a per-example paired Wilcoxon
within each seed (worst-case p across seeds). Per-seed metric files are written next to ``--out``.

Usage:
  python scripts/run_rerank_mealrec.py --path meal_course.txt --dataset mealrec_h \
      --min-size 3 --seeds 5 --out results/_working/rerank_mealrec_h.json

Ablation arms (paper appendix "Reranker component ablation"): swap --emb-source
{cf,random,content}, --svd-dim {32,64,128,256}, --top-m, --retrieval {cooc,pop}. The content arm
needs --item-emb (a .npy of per-item sentence embeddings, MiniLM in the paper).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bundlebench.baselines import fit_baselines
from bundlebench.protocol import evaluate, summarize
from bundlebench.rerank import fit_retrieve_rerank
from bundlebench.stats import paired_wilcoxon

CMP_METRICS = ("hit@1", "mrr", "recall@10", "recall@20")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--path", required=True, help="bundle-item edgelist (see DATASHEET.md)")
    ap.add_argument("--dataset", default="mealrec")
    ap.add_argument("--format", default="edgelist", choices=["edgelist", "csv", "steam"])
    ap.add_argument("--min-size", type=int, default=3, help="3 => observe 2, hold out 1 (|G|=1)")
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--test-limit", type=int, default=5000)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5,
                    help="reranker fit seeds (co-occ is deterministic)")
    ap.add_argument("--emb-source", default="cf", choices=["cf", "random", "content"])
    ap.add_argument("--item-emb", default="", help=".npy content embeddings (content arm only)")
    ap.add_argument("--svd-dim", type=int, default=64)
    ap.add_argument("--top-m", type=int, default=50)
    ap.add_argument("--retrieval", default="cooc", choices=["cooc", "pop"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bundlebench.data import load_completion

    data = load_completion(
        args.dataset, args.path, args.format, min_size=args.min_size, test_frac=args.test_frac,
        test_limit=args.test_limit, seed=args.split_seed,
    )
    cooc = fit_baselines(data.train, data.n_items)["cooccurrence"]
    item_emb = np.load(args.item_emb) if args.item_emb else None

    base_acc = evaluate(data, [cooc], ks=(1, 10, 20))
    per_seed: list[dict] = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seeds):
        rr = fit_retrieve_rerank(
            data.train, data.n_items, emb_source=args.emb_source, item_emb=item_emb,
            svd_dim=args.svd_dim, top_m=args.top_m, retrieval=args.retrieval, seed=seed,
        )
        acc = evaluate(data, [rr], ks=(1, 10, 20))
        means = summarize(acc)[rr.name]
        tests = {
            k: paired_wilcoxon(
                list(acc[rr.name][k]), list(base_acc[cooc.name][k]), alternative="greater"
            )
            for k in CMP_METRICS
        }
        row = {"seed": seed, "means": means, "rr_gt_cooc": tests}
        per_seed.append(row)
        seed_file = out_path.with_name(f"{out_path.stem}_seed{seed}.json")
        seed_file.write_text(json.dumps(row, indent=2, default=float))
        print(f"seed {seed}: hit@1 {means['hit@1']:.4f} "
              f"(p={tests['hit@1']['p_value']:.3g})", flush=True)

    cooc_means = summarize(base_acc)[cooc.name]
    hit1 = [r["means"]["hit@1"] for r in per_seed]
    result = {
        "dataset": args.dataset, "n_items": data.n_items, "n_test": data.n_test,
        "config": {k: v for k, v in vars(args).items() if k != "out"},
        "cooccurrence": cooc_means,
        "retrieve_rerank_median": {
            k: float(np.median([r["means"][k] for r in per_seed])) for k in per_seed[0]["means"]
        },
        "seed_consistency": {
            "all_seeds_beat_cooc_hit@1": bool(all(h > cooc_means["hit@1"] for h in hit1)),
            "n_seeds": args.seeds,
        },
        "per_example_worst_p": {
            k: max(r["rr_gt_cooc"][k]["p_value"] for r in per_seed) for k in CMP_METRICS
        },
    }
    out_path.write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result["retrieve_rerank_median"], indent=2))
    print(f"[save] {out_path} (+ per-seed files)")


if __name__ == "__main__":
    main()
