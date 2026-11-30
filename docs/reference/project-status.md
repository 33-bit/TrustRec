# Project status and evidence boundary

This record describes the project on 2026-11-25. Every task in [`backlog.md`](../tasks/backlog.md) (`T0.1` through `T8.1`, including `T6.4` and `T7.5`) is complete. A design target is not a measured result; every reported claim links to a manifest and hash.

## Completed data and NLP work

The repository contains tools, contracts, ADRs, specs, plans, and tasks. Snapshot code validates IDs, cutoffs, ordering, metadata scope, repeated user-item pairs, duplicate groups, and source hashes. Leakage checks cover timestamps, target IDs, metadata, evaluation sets, and frozen pseudo-test use.

- **Full snapshot (`T1.1`–`T1.3`)**: `video_games-full-d6c4efeb74aa` scans 4,624,615 reviews and 137,269 metadata rows, keeping 1,717,097 interactions, 49,749 items, 1,031,539 users, and 100% metadata coverage.
- **Game-only view (`ADR-0021`, `ADR-0022`, `T8.1`)**: `video_games-full-d6c4efeb74aa-games` removes 222 store-credit items and 1,015 hardware/accessory items at `t1`, leaving 1,434,666 fit interactions and 60,249 test targets across 47,307 eligible test users.
- **Aspect labels (`T2.1`–`T2.3`, `T6.2`)**: `gpt-6-luna` labeled all 1,545,387 pre-`T1` reviews (3,490,130 curated labels, 0 text/offset mismatches). `T2.2` froze an independent 100-unit `llm_pseudo_test` split, and `T2.3` recorded dictionary (`0.5085` aspect micro F1) and TF-IDF + Linear SVM (`0.0920`) pseudo-label consistency.

## Completed ranking, explanation, and audit work

- **Full-catalog evaluation (`T6.4`, `ADR-0017`)**: On all 61,775 `t1` users, ADR-0017 H0 reaches NDCG@10 `0.1071` (+0.0007 over B5 60d at `0.1064`), with B3 PPR at `0.0284`, B0 at `0.0268`, B2 at `0.0264`, and B1 at `0.0256`. Removing the aspect term leaves H0 within +0.0001 NDCG@10, leading to [ADR-0018](../adr/0018-explanation-first-research-focus.md) (explanations as the primary contribution).
- **Game-only evaluation (`T8.1`, `ADR-0022`)**: On 47,307 game-only `t1` users, the reselected H0 (graph 0.4, recency 0.4, aspect 0.2, 30-day window) reaches NDCG@10 `0.0238` (+0.0009 [+0.0005, +0.0013] over B5 30d at `0.0229`, Recall@10 `0.0515`, NDCG@5 `0.0168`, NDCG@20 `0.0369`), satisfying the ADR-0018 guardrail.
- **Explanations and faithfulness (`T7.1`, `T7.2`, `T8.1`)**: For the game-only H0 top-10 (`473,070` recommendations), `99.60%` carry a supported claim pre-verification; `98.20%` of `60,607` aspect-scored claims pass the evidence-removal faithfulness test (`14.39%` leave top-10 on cited removal vs `1.33%` on random removal).
- **Passage verification and independent audit (`T7.3`, `T8.1`, `ADR-0020`)**: Verified locally across all `6,843` displayed claims via `gpt-6.1-sol` (`adr0020-passage-verify-batch-v1`, keeping `6,746` claims / `99.57%` recommendation coverage) and audited across `330` claims via `deepseek-v4-pro` (`86.7%` stratified derived support, `93.3%` / `90.4%` exposure-weighted top-30 support, `952/952` traceable passages, reported as LLM agreement rather than human ground truth).

## Completed demo and reproducibility bundle (`T7.5`)

- **Real-data Streamlit demo (`app/demo.py`, `app/streamlit_app.py`, `scripts/build_demo_bundle.py`)**: `artifacts/demo/games_t1_demo_bundle.json` serves 4 real showcase users from the verified game-only `t1` outputs (`39/39` supported claims `display_verified: true`, supporting/opposing passages, refusal reasons, cold-start general-description warnings, interactive temporary priorities, 3-hop PageRank graph paths, and Tab 2 accuracy, ADR-0020 verification, and `deepseek-v4-pro` audit tables). `app/demo_bundle.json` remains checked in as the synthetic fallback.
- **Reproducibility report bundle (`configs/report_bundle.json`, `scripts/package_report.py`)**: `reports/generated/t7-5-verified/` (`t7-5-trustrec-report-v3`, manifest [`t7_5_reproducibility.manifest.json`](../tasks/t7_5_reproducibility.manifest.json)) packages all real explanation, ADR-0020 verification, independent audit (`copy: false`), game-only accuracy, full-catalog accuracy, snapshot, NLP consistency, and demo lineage records with verified SHA-256 checksums and zero `external_pending` runs, while preserving [`t5_3_reproducibility.manifest.json`](../tasks/t5_3_reproducibility.manifest.json) untouched per ADR-0011.

## Evidence boundaries

- Generated Parquet tables, rankings, model weights, and report bundles stay outside Git per [ADR-0008](../adr/0008-external-artifact-boundary.md).
- Manual human gold labeling is not required; a 30-claim stratified CSV (`reports/generated/t7-5-human-check-sample.csv`) is exported outside Git for spot-check review.
- Verification caches (`verifier_cache_gpt-6.1-sol.jsonl`) and judge outputs containing raw review excerpts stay external outside Git (`availability: "external"`, `"copy": false` on `game_independent_audit`).
