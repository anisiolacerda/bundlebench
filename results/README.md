# Per-seed result files

The committed evidence behind every table in the paper. Each JSON holds per-method metric means,
the rho=100 faithfulness-gate numbers where applicable, and the per-example paired-Wilcoxon
significance blocks; every p-value in the paper reproduces from these files with
`bundlebench.stats`.

## Files → paper claims

| file(s) | backs | protocol |
|---|---|---|
| `spotify90/stage9_sasrec_t20k.json` | Table 2 Spotify SASRec / co-occ rows | train-limit 20,000 (reproduces the paper co-occ F1 .053) |
| `spotify90/stage9_setcompleter_t20k.json` | Table 2 Spotify SetCompleter row | train-limit 20,000 |
| `spotify90/stage9_setcompleter_idonly.json` | Finding 3 ID-only ablation (.085 → .038, a content effect) | train-limit 80,000, CLHE features removed |
| `spotify90/stage9_{sasrec,setcompleter}.json` | robustness reference (more training data) | train-limit 80,000 |
| `pog/stage9_{sasrec,setcompleter}.json` | Table 2 POG rows | all 29,703 train bundles |
| `breadth/{youshu,netease,ifashion,steam}_stage9.json` | Table 3 / Finding 3 breadth rows | `python -m bundlebench --neural`, test-limit 2,000 |
| `mealrec/mealrec_{h,l}_rerun.json` + `mealrec/gt_ranks/*.npy` | Table 4 / Finding 5 (retrieve-then-rerank, 5 seeds; per-example gt ranks for the paired tests) | full catalog, `scripts/run_rerank_mealrec.py` |
| `mealrec/mealrec_h_content_rerun.json` | Finding 5 content-arm tie | MiniLM embeddings |
| `ablations/ab1_rho_*.json` | Appendix C.1 rho-inflation sweep | `scripts/ablation_rho_sweep.py` |
| `ablations/ab2_*.json`, `ablations/AB2_summary.json` | Appendix C.2 reranker component ablation | `run_rerank_mealrec.py` ablation arms |
| `ablations/ab7_spotify_ns*.json` | Appendix C.3 DDBC decode-budget sweep | `scripts/eval_ddbc_fullcatalog.py`, archived decodes |
| `ablations/ab8_*_min*.json` | Appendix C.4 SASRec construction / threshold ablation | `scripts/ablation_sasrec_construction.py` |
| `ablations/FINDINGS.md` | narrative summary of the four appendix ablations | |

## Headline

SASRec collapses to roughly the popularity floor full-catalog and loses to co-occurrence on every
adequately powered catalog (Spotify-90, POG, Youshu, NetEase, iFashion; p up to 7.9e-220). Steam
(252 train / 28 test bundles) is underpowered and reported only as a caveat. SetCompleter beats
co-occurrence only on Spotify-90, where 768-d CLHE content features exist; the ID-only ablation
shows the win is a content effect.

## Model checkpoints

Trained model checkpoints and the DDBC RVQ token caches are not committed (~GBs; they exceed
repository hosting). They are archived with the paper's DOI record. Baseline scoring is
deterministic given a fixed `--seed`, so every feature-free number above reproduces from the code
alone; the learned rows regenerate with the commands in `README.md` within run-to-run variance.
