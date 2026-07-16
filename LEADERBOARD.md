# The BundleBench Leaderboard

The corrected full-catalog standing of bundle completion. All numbers are Protocol B (rank every
catalog item, no negative sampling; set metrics use the oracle target size `|G|`, granted
identically to every method). Per-seed result files behind every row are committed under
`results/`; every significance claim reproduces from them with `bundlebench.stats`.

**The honest target:** beat the simple feature-free family full-catalog, without rich content
features, and pass the four diagnostics while doing it.

## Home benchmarks (DDBC's own): full catalog

Spotify-90 (254,155 items, 969 test, |G| = 45):

| method | F1 | Jaccard | OAS | hit@1 | MRR | r@100 |
|---|---:|---:|---:|---:|---:|---:|
| SetCompleter (non-seq, CLHE content) | **.085** | **.046** | **.668** | **.162** | **.296** | **.146** |
| co-occurrence | .053 | .028 | .601 | .103 | .200 | .090 |
| DDBC (EMA) | .033 | .017 | .661 | .061 | .136 | .065 |
| DDBC (raw) | .032 | .017 | .660 | .049 | .125 | .064 |
| SASRec (seq) | .011 | .006 | .423 | .014 | .052 | .022 |
| popularity | .016 | .008 | .405 | .024 | .061 | .030 |

POG_k=4 (31,217 items, 969 test, |G| = 2):

| method | F1 | Jaccard | OAS | hit@1 | MRR | r@100 |
|---|---:|---:|---:|---:|---:|---:|
| SetCompleter (non-seq) | .031 | .022 | .454 | .038 | .078 | .253 |
| co-occurrence | **.139** | **.100** | **.479** | **.190** | **.262** | **.341** |
| DDBC (EMA) | .074 | .050 | .474 | .130 | .141 | .113 |
| DDBC (raw) | .070 | .047 | .476 | .120 | .130 | .104 |
| SASRec (seq) | .083 | .055 | .318 | .094 | .171 | .311 |
| popularity | .084 | .056 | .318 | .098 | .178 | .329 |

Notes. Co-occurrence beats DDBC on every exact-completion metric on both benchmarks (paired
Wilcoxon, all surviving the m=29 Bonferroni correction). DDBC keeps one honest edge: OAS on
Spotify (semantic closeness, not exact completion); the edge does not replicate on POG.
SetCompleter's Spotify lead is a content effect from the rich 768-d CLHE features: the ID-only
ablation drops it to .038, below co-occurrence, and it does not transfer to POG.

## Breadth leaderboard: full-catalog F1, seven completion re-casts

Observe half, `|B| >= 4`, ranked against the whole catalog. CF = PPMI-SVD; item-kNN =
L2-normalised co-occurrence; the learned families run ID-only (these catalogs ship no content
features). Bold = best per row.

| dataset | items | popularity | co-occ | CF | item-kNN | SASRec | SetComp. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Youshu | 28,074 | .013 | .094 | .038 | **.101** | .011 | .037 |
| NetEase | 123,628 | .003 | .150 | .074 | **.156** | .007 | .043 |
| Steam* | 2,787 | .000 | .043 | .055 | .121 | .000 | .000 |
| iFashion | 42,563 | .002 | **.017** | .003 | .004 | .004 | .003 |
| BundleRec-clothing | 4,487 | .000 | **.268** | .213 | .240 | .000 | .000 |
| BundleRec-electronic | 3,499 | .006 | .256 | **.280** | .274 | .000 | .008 |
| BundleRec-food | 3,767 | .000 | .164 | .169 | **.182** | .000 | .000 |

*Steam retains 28 test bundles after the `|B| >= 4` filter: underpowered, reported as a caveat,
never bolded, excluded from significance claims.

Notes. Both learned families sit at or near the popularity floor on every catalog. Among the
feature-free baselines no single method dominates: the winner tracks catalog density and bundle
size, which is why the benchmark spans eleven catalogs and why a single-dataset leaderboard
misleads.

## Retrieve-then-rerank (dense catalogs; full catalog, median over 5 seeds)

| dataset | method | hit@1 | r@10 | r@20 | MRR |
|---|---|---:|---:|---:|---:|
| MealRec+H | retrieve-rerank | **.164** | **.501** | **.634** | **.273** |
| | co-occurrence | .132 | .468 | .631 | .241 |
| MealRec+L | retrieve-rerank | **.164** | **.553** | **.700** | **.289** |
| | co-occurrence | .149 | .538 | .681 | .269 |

Confirmed win on MealRec+H (per-example tests survive the m=29 correction in every seed);
MealRec+L is directionally consistent (4/5 seeds at p < .05). The component ablation attributes
most of the gain to the popularity-aware scaffold rather than the learned embedding, and the
pipeline does not transfer to the sparse 254k-item Spotify catalog. Content similarity is not
complementarity: the MiniLM arm only ties co-occurrence.

## Adding an entry

Open a pull request that:

1. adds your row(s) to the relevant table above, with the harness version and split seed;
2. commits your per-seed result files under `results/<your-method>/`;
3. includes the four diagnostic outputs (`bundlebench.diagnostics`) for each catalog claimed;
4. states what the method conditions on (it must be the identical observed seed, fit on training
   bundles only, tuned only on the `--val-frac` validation partition).

See `CONTRIBUTING.md` for the full checklist. Entries are verified by re-running the released
harness on the submitted result files before merge.
