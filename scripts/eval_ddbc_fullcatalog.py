"""Re-score a trained DDBC decode full-catalog (paper Table "Full-catalog leaderboard").

Consumes the decode artifacts archived with the paper's DOI record (they exceed repository
hosting) and runs them through the identical Protocol-B harness as every baseline:

* ``--split-dir`` -- DDBC's fixed split as three text files, one bundle per line of
  space-separated item ids: ``train.txt``, ``test_input.txt`` (observed seeds), ``test_gt.txt``
  (held-out items). Spotify-90: 969 test lines, |G|=45; POG_k4: 969 lines, |G|=2.
* ``--item-features`` -- the CLHE item embeddings released with DDBC (``.npy``, one row per
  catalog item); used for the decode's cosine retrieval and for OAS.
* ``--decode`` -- the decode output: a ``.npz`` holding one reconstructed-slot array per test
  bundle (keys ``recon_0 .. recon_{n-1}``, each ``(n_slots, D)``), produced by running the
  archived checkpoint's masked-diffusion sampling (decode configuration: configs/ddbc_decode.yaml).

The set-level metrics use DDBC's own greedy without-replacement retrieval with the candidate pool
widened to the whole catalog; the ranking metrics use the max-cosine full-catalog extension.
Co-occurrence and popularity are fit on ``train.txt`` for the paired comparison.

Usage:
  python scripts/eval_ddbc_fullcatalog.py --split-dir spotify90/ \
      --item-features clhe_features.npy --decode decode_ema_seed0.npz \
      --out results/_working/ddbc_spotify90.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bundlebench.baselines import fit_baselines
from bundlebench.data import CompletionData
from bundlebench.ddbc import PrecomputedScorer, greedy_from_sims, slot_pool_scores, unit_normalize
from bundlebench.metrics import f1_jaccard, oas
from bundlebench.protocol import evaluate, summarize
from bundlebench.stats import paired_wilcoxon

CMP_METRICS = ("f1", "jaccard", "hit@1", "mrr", "recall@100")


def read_bundles(path: Path) -> list[list[int]]:
    lines = path.read_text().splitlines()
    return [[int(x) for x in line.split()] for line in lines if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--item-features", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--name", default="ddbc")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = Path(args.split_dir)
    train = read_bundles(d / "train.txt")
    te_in = read_bundles(d / "test_input.txt")
    te_gt = read_bundles(d / "test_gt.txt")
    item_unit = unit_normalize(np.load(args.item_features))
    n_items = item_unit.shape[0]
    data = CompletionData("ddbc_split", n_items, train, te_in, te_gt)

    decode = np.load(args.decode)
    recons = [decode[f"recon_{i}"] for i in range(data.n_test)]

    # Full-catalog score matrix (ranking metrics) + DDBC's own greedy set retrieval (set metrics).
    scores = np.zeros((data.n_test, n_items), dtype=np.float32)
    ddbc_f1 = np.zeros(data.n_test)
    ddbc_jac = np.zeros(data.n_test)
    ddbc_oas = np.zeros(data.n_test)
    all_ids = np.arange(n_items, dtype=np.int64)
    for i, (obs, gt, recon) in enumerate(zip(te_in, te_gt, recons, strict=True)):
        scores[i] = slot_pool_scores(recon, item_unit, observed=obs)
        sims = unit_normalize(recon) @ item_unit.T
        sims[:, np.asarray(obs, dtype=np.int64)] = -np.inf
        picks = greedy_from_sims(sims, all_ids, n_pick=len(gt))
        fj = f1_jaccard(picks, gt)
        ddbc_f1[i], ddbc_jac[i] = fj["f1"], fj["jaccard"]
        ddbc_oas[i] = oas(picks, gt, item_unit)

    ddbc = PrecomputedScorer(args.name, scores)
    baselines = fit_baselines(data.train, data.n_items)
    acc = evaluate(data, [ddbc, baselines["cooccurrence"], baselines["popularity"]],
                   item_unit=item_unit)
    # Replace the top-set metrics for DDBC with its faithful greedy-retrieval sets.
    acc[args.name]["f1"], acc[args.name]["jaccard"] = ddbc_f1, ddbc_jac
    acc[args.name]["oas"] = ddbc_oas

    means = summarize(acc)
    tests = {
        k: paired_wilcoxon(
            list(acc["cooccurrence"][k]), list(acc[args.name][k]), alternative="greater"
        )
        for k in CMP_METRICS
    }
    out = {"split_dir": str(d), "n_items": n_items, "n_test": data.n_test,
           "means": means, "cooc_gt_ddbc": tests}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({m: means[m]["f1"] for m in means}, indent=2))
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
