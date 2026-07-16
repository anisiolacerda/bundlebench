#!/usr/bin/env bash
# Reproduce the breadth leaderboard (paper Table "Broader leaderboard") end-to-end from each
# catalog's public source file. One `python -m bundlebench` invocation per catalog; see
# DATASHEET.md for the download link behind every path. Feature-free rows are deterministic in
# --seed; the learned rows (--neural) match within run-to-run variance. CPU works; GPU is faster.
#
# Usage: DATA=/path/to/downloads bash scripts/run_breadth.sh [--neural --device cuda]
set -euo pipefail

DATA="${DATA:?set DATA to the directory holding the downloaded public catalog files}"
EXTRA="${*:-}"
OUT=results/_working
mkdir -p "$OUT"

run () { # name path format
  echo "== $1 =="
  python -m bundlebench --dataset "$1" --path "$2" --format "$3" \
    --seed 0 --out "$OUT/$1.json" $EXTRA
}

run youshu   "$DATA/MultiCBR/datasets/Youshu/bundle_item.txt"   edgelist
run netease  "$DATA/MultiCBR/datasets/NetEase/bundle_item.txt"  edgelist
run ifashion "$DATA/MultiCBR/datasets/iFashion/bundle_item.txt" edgelist
run steam    "$DATA/Steam/bundle_data.json"                     steam
run bundlerec_clothing   "$DATA/bundle_recommendation/dataset/clothing/bundle_item.csv"    csv
run bundlerec_electronic "$DATA/bundle_recommendation/dataset/electronic/bundle_item.csv"  csv
run bundlerec_food       "$DATA/bundle_recommendation/dataset/food/bundle_item.csv"        csv

echo "done -- per-catalog JSON in $OUT/ (means + paired Wilcoxon vs co-occurrence)"
