# Ablation findings (paper Appendix C)

Narrative summary of the four protocol/baseline ablations. All numbers reproduce from the JSON
files in this directory; the reference arms reproduce the paper's Table 4 exactly. C.1 and C.2
are CPU-reproducible; C.3 and C.4 use one GPU pass.

## C.2 — Retrieve-then-rerank component ablation

MealRec+H (n=4,677) / +L (n=1,181), 5 seeds, hit@1 median. Co-occurrence reference: **H 0.132,
L 0.149**. Every arm is the retrieve-then-rerank scaffold (co-occurrence top-M candidates,
reordered by a fitted logistic combiner over [co-occurrence, embedding-similarity,
log-popularity]) with one component swapped.

| arm | H hit@1 | L hit@1 | note |
|---|---|---|---|
| co-occurrence (reference) | 0.132 | 0.149 | baseline |
| **rerank, CF d=64 (published)** | **0.164** | **0.164** | reproduces Table 4 |
| rerank, content (MiniLM) | 0.132 (n.s.) | 0.154 (n.s.) | content adds nothing |
| rerank, random embedding (control) | 0.168 | 0.172 | also beats co-occurrence |
| rerank, CF d=32 | 0.146 | 0.158 | |
| rerank, CF d=128 | 0.184 | 0.188 | |
| rerank, CF d=256 | **0.190** | **0.202** | best; monotone in rank |
| top-M in {20, 100, 200} | 0.163–0.164 | 0.164 | a non-knob (robust) |
| retrieval = popularity | 0.160 | 0.136 (loses) | co-occ candidates load-bearing |

Three separable findings:

1. **The scaffold carries most of the published d=64 gain, not the CF embedding.** A
   random-embedding control also beats co-occurrence (H 0.168, L 0.172; seed-level p=0.031, all
   5 seeds). The fitted fusion weights explain it: with random embeddings the combiner leans on
   log-popularity (weight ~1.08/0.88 on H/L); with CF embeddings the log-popularity weight
   collapses to ~0.04 and the CF-similarity weight rises to ~1.22. A chunk of the published
   0.132 → 0.164 gain is popularity-aware re-blending of co-occurrence's high-recall candidates,
   achievable with no learned embedding. This is not leakage: the fusion is fit on train pools
   and evaluated on test.
2. **A genuine CF-embedding signal exists but separates clearly only at rank d >= 128.** The arms
   are monotone in d: d=32 (0.146) < random ~ d=64 (0.164–0.168) < d=128 (0.184) < d=256
   (0.190/0.202). At the published d=64 the CF arm is statistically indistinguishable from the
   random-scaffold control. Claiming d=256 would require selecting it on the validation split
   (the submitter workflow), not on test.
3. **Content embeddings contribute nothing, and co-occurrence candidates are load-bearing.**
   MiniLM ties co-occurrence (confirming "content is not complementarity"), and swapping
   retrieval to popularity candidates loses on +L.

Caveat: the seed-level p=0.031 is the 5-seed one-sided Wilcoxon floor (1/32), a consistency
statement; the headline arms additionally carry the per-example paired test (n=4,677 / 1,181) as
the paper's Table 4 rows do.

## C.1 — Shortlist-size (rho) inflation sweep

Feature-free baselines, four catalogs, Protocol B. The same-convention inflation is per-item
shortlist hit@1 divided by per-item full-catalog top-1 (>= 1 by construction; = 1.0 at rho=full).

| catalog | items | popularity | PPMI-SVD CF | item-kNN | co-occurrence |
|---|---|---|---|---|---|
| Youshu | 28k | 37x | 45x | 24x | 22x |
| iFashion | 43k | full~0 | 34x | 44x | 6.8x |
| NetEase | 124k | 113x | 40x | 14x | 15x |
| **Spotify-90** | **254k** | **104x** | **194x** | **104x** | **106x** |

Findings:

1. **Robust: inflation grows monotonically as rho shrinks**, in every catalog and every method
   (NetEase popularity: 883x at rho=5, 113x at rho=100, 33x at rho=500, 1.0x at full).
2. **Robust: the shortlist inflates weak methods far more than strong ones — the reversal
   mechanism.** Popularity inflates 37–113x (or unboundedly where its full-catalog top-1 rounds
   to 0); strong co-occurrence inflates only 7–24x. iFashion is the cleanest single row: on the
   per-bundle ratio popularity inflates 16.6x vs co-occurrence's 2.4x, so popularity looks
   comparable inside the shortlist while co-occurrence is 6.6x better full-catalog (0.0264 vs
   0.0040).
3. **Caution: the catalog-size trend is suggestive but not monotone.** Spotify-90 (254k) shows
   the most extreme inflation (~100–200x for every method) because per-item full-catalog top-1 is
   tiny at that scale, but iFashion (43k) shows lower co-occurrence inflation (6.8x) than Youshu
   (28k, 22x). Inflation magnitude tracks the method's per-item full-catalog difficulty, not
   catalog size alone. The honest statement: a rho=100 shortlist inflates every method by ~100x
   on a realistic 254k catalog.

Steam (n=28 test) is excluded from the same-convention headline: every method's per-item
full-catalog top-1 rounds to 0, so the ratio is undefined; entries are reported as "full~0"
rather than a numeric ratio, with the standing underpowered caveat.

## C.3 — DDBC decode-budget sweep (Spotify-90, 969 test, masked, EMA)

Co-occurrence is decode-independent: **hit@1 0.106, recall@100 0.096, MRR 0.209**.

| n steps | DDBC hit@1 | DDBC recall@100 | DDBC MRR | co-occ > DDBC recall@100 |
|---:|---:|---:|---:|---:|
| 5 | 0.0433 | 0.0632 | 0.121 | p=7.9e-43 |
| 10 | 0.0475 | 0.0647 | 0.126 | p=8.2e-40 |
| 25 (paper default) | 0.0495 | 0.0652 | 0.131 | p=6.5e-41 |
| 50 | 0.0516 | 0.0664 | 0.133 | p=1.2e-36 |
| 100 | 0.0568 | 0.0658 | 0.138 | p=1.7e-38 |

More decode steps help DDBC monotonically but marginally: hit@1 rises 0.043 → 0.057 across a 20x
budget increase, recall@100 saturates near 0.066, and co-occurrence wins recall@100 at every
setting. The gap is structural, not a step-count artifact. The POG decode sweep is deferred (its
full-catalog decode inputs are not part of the released POG package), the non-DDBC-catalog
boundary noted in the paper's Discussion.

## C.4 — SASRec one-shot vs sequential construction, at min-size 4 and 2

SASRec trained once per (catalog, threshold), decoded both ways; full-catalog F1, paired Wilcoxon.
The Protocol-B evaluator scores one-shot; this ablation exercises the sequential `.construct()`
path the paper's Methods describe.

| catalog | min-size | n test | co-occ F1 | one-shot F1 | seq F1 | seq > one-shot p | co-occ > seq p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Youshu | 4 ≡ 2 | 477 | 0.092 | 0.0039 | 0.0041 | 0.27 | 6.5e-48 |
| iFashion | 4 | 1,741 | 0.017 | 0.0061 | 0.0061 | 0.65 | 1.2e-06 |
| iFashion | 2 | 2,000 | 0.024 | 0.0059 | 0.0067 | 0.18 | 7.3e-10 |
| NetEase | 4 ≡ 2 | 2,000 | 0.149 | 0.0075 | 0.0075 | 0.57 | 1.0e-218 |
| Steam* | 4 | 28 | 0.043 | 0.0000 | 0.0000 | 1.0 | 0.25 |
| Steam* | 2 | 60 | 0.107 | 0.0000 | 0.0000 | 1.0 | 9.8e-4 |

*underpowered; not evidence.

Findings:

1. **The construction does not change the conclusion.** Sequential and one-shot F1 are
   statistically indistinguishable everywhere (the two paths are distinct computations, e.g.
   iFashion min-2: 0.0059 vs 0.0067). The breadth leaderboard's one-shot SASRec was not an
   artificially weak decode.
2. **Nor does the threshold.** Co-occurrence beats both constructions at min-size 4 and 2 on
   every adequately powered catalog. Youshu and NetEase are identical at both thresholds because
   those catalogs contain no bundles of size 2–3 (verified via usable-bundle counts: Youshu 4,294
   train bundles at both; NetEase 20,864 at both); iFashion genuinely changes (25,694 vs 15,677
   train) and co-occurrence still wins at both.
3. **Absolute-level caveat.** This harness's split and co-occurrence path differ slightly from
   the Table 3 script (co-occurrence matches within 2%, e.g. Youshu 0.092 vs 0.094; SASRec is
   high-variance at the floor). Read this ablation for the within-run paired construction and
   threshold comparisons, and Table 3 for absolute breadth numbers, as the paper states.
