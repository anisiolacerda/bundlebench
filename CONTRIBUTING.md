# Contributing

Two ways to contribute: submit a method to the leaderboard, or improve the harness itself.

## Submitting a method to the leaderboard

A submission is a scorer: an object with a `name: str` attribute and a
`score(observed: list[int]) -> np.ndarray` method returning a full-catalog score vector
`f(S) in R^N` from the observed seed items. That is the entire interface; the harness does the
rest (seed masking, ranking, set construction at the oracle target size, metrics, paired tests).

```python
import numpy as np
from bundlebench.data import load_completion
from bundlebench.protocol import evaluate, summarize

class MyMethod:
    name = "my_method"
    def __init__(self, train, n_items): ...   # fit on training bundles ONLY
    def score(self, observed):                 # -> np.ndarray of shape (n_items,)
        ...

data = load_completion("youshu", "bundle_item.txt", "edgelist", val_frac=0.1)
scorer = MyMethod(data.train, data.n_items)
print(summarize(evaluate(data, [scorer])))
```

### The workflow

1. **Fit on train only.** No test bundle, and nothing derived from one, may touch training.
2. **Tune on the validation partition only.** `load_completion(..., val_frac=0.1)` (CLI:
   `--val-frac 0.1 --split val`) carves a deterministic holdout from the train side, disjoint
   from test, with a documented seed convention. Tuning on the fixed test bundles is exactly the
   practice this partition exists to prevent.
3. **Run Protocol B once** on the fixed test split, at the released split seed (`--seed 0`).
4. **Run the four diagnostics** (`bundlebench.diagnostics`) and include their outputs:
   shortlist-inflation, popularity-triviality, the sampler-noise null (stochastic decoders only),
   and the oracle re-rank ceiling.
5. **Ship per-seed result files.** One JSON per training/decode seed (deterministic methods: one
   file), containing per-metric means and enough per-example data for the paired tests. The
   harness's `--out` flag and `scripts/run_rerank_mealrec.py` show the expected shape.
6. **Open a PR** adding your row(s) to `LEADERBOARD.md` and your files under
   `results/<your-method>/`. Entries are verified by re-running the released harness before merge.

### Fairness rules

- Identical observed seed, identical full catalog, for every method compared.
- Content features are allowed but must be declared, and an ID-only ablation is strongly
  encouraged (the paper's SetCompleter case shows why: its only win was a content effect).
- Report both a shortlist and a full-catalog number if you compare against prior shortlist
  results; never compare a shortlist number against a full-catalog one.

## Improving the harness

Development setup:

```bash
pip install -e ".[neural,dev]"
python -m pytest tests/ -q     # all tests must pass
ruff check src/ tests/ scripts/
```

Conventions: type hints on all new functions and methods; every new feature carries at least one
test under `tests/`; keep modules focused and under ~500 lines; numpy/scipy/scikit-learn only in
the core (torch stays behind the lazy imports in `bundlebench.neural` / optional extras).

Protocol-affecting changes (splits, metrics, masking, tie-breaking) require a version bump and a
note in the PR describing the effect on existing leaderboard entries; the leaderboard is versioned
with the repository, so historical entries stay interpretable.
