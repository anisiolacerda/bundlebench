# BundleBench Datasheet

Per-catalog documentation for the eleven BundleBench catalogs, in the datasheets-for-datasets
spirit. BundleBench contributes **derived completion splits, the evaluation harness, reference
baselines, and diagnostics** over existing public bundle datasets; it redistributes no third-party
data. The condensed version of this document appears as an appendix of the paper; access links below
were verified live at release time (2026-07).

**Split construction (all catalogs).** A bundle is a set of catalog items. Test bundles observe
`ceil(|B|/2)` items and hold out the rest; on the breadth catalogs only bundles with `|B| >= 4` are
used, so both halves carry at least 2 items (a `min-size 2` re-run reproduces the same conclusions;
see paper §6, footnote). Splits are deterministic in the released seed. A validation partition for
hyperparameter tuning is carved from the training bundles (never from test) via `--val-frac`; see
"Submitting a new method" in the README/paper.

**Fields consumed (all catalogs).** Bundle–item memberships and item metadata/features only. No user
identifiers are consumed or redistributed, including where source releases contain pseudonymous
user-interaction records (details per catalog below).

---

## Spotify-90 (playlist)

- **Source / citation:** derived from the Spotify Million Playlist Dataset (MPD); Chen, Lamere,
  Schedl, Zamani, *RecSys Challenge 2018: Automatic Music Playlist Continuation*, RecSys 2018.
- **Access / license:** **gated, research-only.**
  [AIcrowd challenge page](https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge);
  the page currently marks the download as unavailable and directs access requests to Spotify
  Research. We ship derivation scripts, not MPD data.
- **Collection context:** 1M playlists created by US Spotify users (2010–2017), released by Spotify
  for the RecSys 2018 challenge. The source is user-generated; BundleBench consumes only
  playlist–track memberships.
- **BundleBench form:** DDBC's fixed 90%-observed split — 254,155 items, 969 test playlists,
  |G| = 45; item features are DDBC's released CLHE embeddings. Evaluated via the paper's DDBC-decode
  pipeline (not the built-in loaders).

## POG (outfit)

- **Source / citation:** Chen et al., *POG: Personalized Outfit Generation for Fashion Recommendation
  at Alibaba iFashion*, KDD 2019.
- **Access / license:** public, registration-free download —
  [POG repo](https://github.com/wenyuer/POG) (Google Drive folder linked from its README;
  non-archival hosting). Research use. The CLHE item features come from the DDBC release.
- **Collection context:** outfits composed by fashion experts on Alibaba iFashion; the release also
  contains large-scale pseudonymous user click logs, which BundleBench does **not** consume.
- **BundleBench form:** POG_k=4 — 31,217 items, 969 test outfits, |G| = 2 (DDBC's split); evaluated
  via the paper's DDBC-decode pipeline.

## MealRec+H / MealRec+L (meal)

- **Source / citation:** Li, Li, Tao, Huang, *MealRec+: A Meal Recommendation Dataset with
  Meal-Course Affiliation for Personalization and Healthiness*, SIGIR 2024.
- **Access / license:** public — [MealRec+ (WUT-IDEA)](https://github.com/WUT-IDEA/MealRecPlus).
  Research use.
- **Collection context:** meal–course affiliations curated from a recipe platform; the release also
  contains user–course interactions, which BundleBench does **not** consume.
- **BundleBench form:** MealRec+H — 7,280 items, 4,677 test; MealRec+L — 10,589 items, 1,181 test;
  |G| = 1. Deterministic observe-half splits; `edgelist` loader.

## Youshu (book)

- **Source / citation:** Chen, Liu, He, Gao, Zheng, *Matching User with Item Set: Collaborative
  Bundle Recommendation with Deep Attention Network* (DAM), IJCAI 2019.
- **Access / license:** public, no registration —
  [MultiCBR datasets](https://github.com/HappyPointer/MultiCBR) (`datasets/Youshu/bundle_item.txt`).
  Research use.
- **Collection context:** user-created book lists from the Youshu platform; source releases include
  pseudonymous user–bundle/user–item interactions, **not** consumed here.
- **BundleBench form:** 28,074 items, 477 test bundles at |B| >= 4; observe-half; `edgelist` loader.

## NetEase (playlist)

- **Source / citation:** Cao, Nie, He, Wei, Zhu, Chua, *Embedding Factorization Models for Jointly
  Recommending Items and User Generated Lists* (EFM), SIGIR 2017.
- **Access / license:** public, no registration —
  [MultiCBR datasets](https://github.com/HappyPointer/MultiCBR) (`datasets/NetEase/bundle_item.txt`).
  Research use.
- **Collection context:** user-created playlists from NetEase Cloud Music; user interactions in the
  source are **not** consumed.
- **BundleBench form:** 123,628 items, 2,000 test bundles at |B| >= 4; observe-half; `edgelist` loader.

## iFashion (outfit)

- **Source / citation:** same Alibaba release as POG (Chen et al., KDD 2019) — the paper treats POG
  and iFashion as two catalogs of one source and says so explicitly.
- **Access / license:** public, no registration —
  [MultiCBR datasets](https://github.com/HappyPointer/MultiCBR) (`datasets/iFashion/bundle_item.txt`;
  original release: [POG repo](https://github.com/wenyuer/POG)). Research use.
- **BundleBench form:** 42,563 items, 1,741 test bundles at |B| >= 4; observe-half, ID-only (no
  content features); `edgelist` loader.

## Steam (game)

- **Source / citation:** Pathak, Gupta, McAuley, *Generating and Personalizing Bundle Recommendations
  on Steam*, SIGIR 2017.
- **Access / license:** public, no registration —
  [McAuley-group Steam bundle data](https://cseweb.ucsd.edu/~jmcauley/datasets.html)
  (`bundle_data.json.gz`). Research use.
- **Collection context:** commercial game bundles from the Steam storefront.
- **BundleBench form:** 2,787 items, **28** test bundles at |B| >= 4 — underpowered; reported as a
  caveat, never bolded, and excluded from significance claims. `steam` loader.

## BundleRec-clothing / -electronic / -food (consumer)

- **Source / citation:** Sun, Yang, Feng, Fang, Qu, Ong, *Revisiting Bundle Recommendation: Datasets,
  Tasks, Challenges and Opportunities for Intent-aware Product Bundling*, SIGIR 2022.
- **Access / license:** public, no registration —
  [BundleRec release](https://github.com/BundleRec/bundle_recommendation)
  (`dataset/<domain>/bundle_item.csv`). Research use.
- **Collection context:** intent-annotated bundles derived from user purchase sessions in three
  e-commerce domains; the session/user data in the source are **not** consumed.
- **BundleBench form:** clothing — 4,487 items, 58 test; electronic — 3,499 items, 60 test; food —
  3,767 items, 67 test (at |B| >= 4; a few hundred training bundles each — the data-starved regime
  discussed in the paper). `csv` loader.

---

**Intended use.** Research evaluation of bundle-completion methods under the full-catalog protocol.
Not for commercial use; each catalog remains governed by its source license. **PII statement:** no
directly identifying information is present in any source release; BundleBench additionally consumes
none of the pseudonymous user-interaction fields those releases contain.
