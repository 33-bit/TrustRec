# Task: T7.5: Real-data report bundle and Streamlit demo

Status: done. Both the verified reproducibility report bundle (`reports/generated/t7-5-verified/`)
and the verified real-data Streamlit demo bundle (`artifacts/demo/games_t1_demo_bundle.json`)
use the measured Video Games results under [ADR-0018](../adr/0018-explanation-first-research-focus.md),
[ADR-0020](../adr/0020-verified-display-passages.md), and
[ADR-0022](../adr/0022-game-only-recommendation-view.md).

## Related records

- Backlog: [`backlog.md`](backlog.md)
- Task matrix: [`task-matrix.md`](task-matrix.md)
- Decisions: [ADR-0018](../adr/0018-explanation-first-research-focus.md), [ADR-0020](../adr/0020-verified-display-passages.md), [ADR-0021](../adr/0021-non-game-items-in-explanations.md), [ADR-0022](../adr/0022-game-only-recommendation-view.md)
- Contracts: [`../specs/demo-contract.md`](../specs/demo-contract.md), [`../specs/serving-contract.md`](../specs/serving-contract.md), [`../specs/report-bundle-contract.md`](../specs/report-bundle-contract.md), [`../specs/result-reporting.md`](../specs/result-reporting.md)
- Prior bundles/tasks: [`t5_2-streamlit-demo.md`](t5_2-streamlit-demo.md), [`t5_3-report-bundle.md`](t5_3-report-bundle.md), [`t6_4-baseline-results.md`](t6_4-baseline-results.md), [`t8_1-game-view.md`](t8_1-game-view.md)

## Real-data demo (`app/demo.py`, `app/streamlit_app.py`, `scripts/build_demo_bundle.py`)

Build command:

```bash
PYTHONPATH=src python3 scripts/build_demo_bundle.py \
  --snapshot-manifest data/processed/video_games/video_games-full-d6c4efeb74aa-games/snapshot.json \
  --evidence artifacts/evidence/t1_gpt-6-luna.jsonl \
  --explanations-dir artifacts/explanations/games_t1_h0_k10_verified \
  --audit-json reports/generated/t8-games-t1-judge-deepseek-v4-pro.json \
  --ranking b5_recent_popularity=artifacts/rankings/games/b5_t1_w30.jsonl \
  --ranking b3_ppr=artifacts/rankings/games/b3_t1.jsonl \
  --ranking h0_fixed_hybrid=artifacts/rankings/games/h0_t1.jsonl \
  --ranking b0_most_popular=artifacts/rankings/games/b0_t1.jsonl \
  --evaluation-metrics reports/generated/t8-games-t1-models.json \
  --export-human-check reports/generated/t7-5-human-check-sample.csv \
  --output artifacts/demo/games_t1_demo_bundle.json
```

Run command:

```bash
make demo-real
```

- Output bundle: `artifacts/demo/games_t1_demo_bundle.json` (ignored by Git; SHA-256 `4aa4ec46b51db1a17d85a7ed98f7fa1b0582af1847d789d24cfc6dde7305503d`; all `39` supported showcase claims carry `display_verified: true` and `116 / 116` cited passages carry `verified: true`).
- Manifest: `artifacts/demo/games_t1_demo_bundle.manifest.json` (SHA-256 `198b32d450178d8b7d9650eef4c1ae9565c3a1d2af4126b42787c14effd86d68`).
- Snapshot: `video_games-full-d6c4efeb74aa-games`, cutoff `2020-08-31T22:46:09.247000+00:00`, dataset hash `3250fe4005bc4789fe420c66c673e9f35ccacc99ce25f7f28b68bf310010a5be`.
- Checked-in synthetic fallback: `app/demo_bundle.json` remains unchanged for offline tests and unconfigured runs (`make demo`).

### Showcase users (internal IDs only; zero reviewer identities)

| Role | User ID | Positive history | What the presenter flow demonstrates |
| --- | --- | --- | --- |
| Low-history rank change | `AGYSVLIOFT5S4HEOO3X6TBERZNZA` | 1 (`Crash Team Racing - Nitro Fueled - PlayStation 4`) | `h0_fixed_hybrid` promotes *Mario Kart 8 Deluxe – Booster Course Pass* and *Super Smash Bros. Ultimate* over B5's *Paper Mario*; 10 aggregated 3-hop PageRank paths; temporary priorities reorder top-5 |
| Mixed & missing reason | `AE2FMGL4IPLA3FHYWYKBEXPKNQFQ` | 1 (`Star Wars Episode III Revenge of the Sith - PlayStation 2`) | Shows conflicting (`gameplay`, *Paper Mario*), negative trade-off (`performance`, *Need for Speed Hot Pursuit 2*), and `insufficient_support` (*Star Wars 1313*, refusal: `support_below_threshold: distinct_authors_below_threshold: effective_sample_size_below_threshold`) |
| Cold-start new user | `AE224OXTOXNUFHZSYLUNTC6X6RFA` | 0 | Ranked by B5 fallback (`aspect_in_score = False`); UI warns that claims are general game descriptions, and moving temporary priority sliders reorders top-4 without modifying learned weights |
| Diverse aspects & trade-offs | `AGOFEG6MFQJO63ZF3ECQU7XDTX2Q` | 1 (`The Outer Worlds Expansion Pass`) | Showcases `content_replay`, `multiplayer`, `value`, `performance`, and negative `controls` (*Final Fantasy XV Deluxe Edition*, 12.2% positive) plus 9 graph paths |

### Human spot-check export

`scripts/build_demo_bundle.py --export-human-check reports/generated/t7-5-human-check-sample.csv`
exported 30 stratified supported claims (10 positive, 10 conflicting, 10 negative, seed 7)
with blank `human_aspect_ok`, `human_polarity_ok`, and `human_about_product` columns
for manual sanity inspection outside Git.

## Report and reproducibility bundle (`reports/generated/t7-5-verified/`)

Commands:

```bash
PYTHONPATH=src python3 scripts/package_report.py --spec configs/report_bundle.json --output-dir reports/generated/t7-5-verified
PYTHONPATH=src python3 scripts/package_report.py --verify-bundle reports/generated/t7-5-verified
```

- Specification: [`configs/report_bundle.json`](../../configs/report_bundle.json) (`bundle_id`: `t7-5-trustrec-report-v3`, 21 claims, 11 commands, 10 runs; zero `external_pending` runs).
- Reproducibility manifest: [`t7_5_reproducibility.manifest.json`](t7_5_reproducibility.manifest.json) (the earlier [`t5_3_reproducibility.manifest.json`](t5_3_reproducibility.manifest.json) stays untouched per ADR-0011).

### Verified display passages and independent audit (`t1`, game-only H0 top-10)

- ADR-0020 passage verification (`gpt-6.1-sol`, `adr0020-passage-verify-batch-v1`, `--batch-size 8`): `artifacts/explanations/games_t1_h0_k10_verified/summary.json` (SHA-256 `4e68ce233de2bc9e89314b011fab2e6773b7d8e14e3347c6816155996dbb4efc`). `6,746` of `6,843` distinct displayed claims (`98.58%`) and `471,058` of `471,200` displayed views (`99.97%`) retain verified passages (`99.57%` supported across all `473,070` recommendations).
- Independent judge audit (`deepseek-v4-pro`, `t7.3-claim-judge-v1`, seed 7, `330` requests, `0` failures): `reports/generated/t8-games-t1-judge-deepseek-v4-pro.json` (SHA-256 `f98e65fd499d1660b179390fd6c5dfe3332e2e4ea2feb91c3d182f25e288a694`, `copy: false` in `configs/report_bundle.json`). `952 / 952` cited passages trace to source reviews; across `300` direction-stratified claims, `86.7%` derive support (`positive` `88.0%`, `negative` `80.0%`, `mixed` `92.0%`; `94.8%` aspect-correct; `100.0%` about-product); on the top-30 most-shown claims, derived support is `93.3%` (`90.4%` weighted by exposure). These judge numbers measure cross-vendor LLM agreement rather than human ground truth.

### Primary results: Explanations (`t1`, game-only H0 top-10)

Artifact: `artifacts/explanations/games_t1_h0_k10/summary.json` (SHA-256 `3d0553e18579c74c9c3bb0c168b571a26beacd0e75f1a2401f850cbdc428a28e`).
Checks: `ranking_matches_saved_file = true`, `max_profile_gap_vs_ranker = 2.78e-17`, `4,951` distinct explained items, `473,070` recommendations across `47,307` users.

| Group | Recommendations | Supported | Insufficient support |
| --- | --- | --- | --- |
| Overall (pre-verification) | 473,070 | 99.60% | 0.40% |
| Aspect in score (warm users) | 62,120 | 97.56% | 2.44% |
| Cold-start fallback (descriptive only) | 410,950 | 99.91% | 0.09% |
| History `no_history` | 404,590 | 100.00% | 0.00% |
| History `1-2` | 43,520 | 97.12% | 2.88% |
| History `3-5` | 13,090 | 97.31% | 2.69% |
| History `>5` | 11,870 | 97.78% | 2.22% |
| Item popularity `1-9` | 917 | 21.81% | 78.19% |
| Item popularity `10-99` | 130,200 | 99.49% | 0.51% |
| Item popularity `100-999` | 187,014 | 99.74% | 0.26% |
| Item popularity `>=1000` | 154,939 | 100.00% | 0.00% |
| Item age `<60d` | 173,702 | 99.76% | 0.24% |
| Item age `60-364d` | 129,884 | 99.83% | 0.17% |
| Item age `1-3y` | 92,741 | 99.78% | 0.22% |
| Item age `>=3y` | 76,743 | 98.64% | 1.36% |

Faithfulness (`60,607` tested recommendations where aspect enters the score):
`59,518` faithful (`98.20%`); `8,721` (`14.39%`) leave top-10 after cited removal vs `804` (`1.33%`) after random removal; median absolute score delta `0.0204` vs `0.0011`.

### Accuracy guardrail: Game-only `t1` (`video_games-full-d6c4efeb74aa-games`, 47,307 users)

Metrics: `reports/generated/t8-games-t1-models.json` (SHA-256 `3a32764a472b7b190828b547e7e90f2b816bb796e94956141f63d9f3bf500311`), zero exclusions.

| Model | NDCG@5 | NDCG@10 | Diff NDCG@10 vs B5 [95% CI] | NDCG@20 | Recall@5 | Recall@10 | Recall@20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `h0_fixed_hybrid` | 0.0168 | **0.0238** | +0.0009 [+0.0005, +0.0013] | 0.0369 | 0.0308 | **0.0515** | 0.1027 |
| `h0_no_aspect` | 0.0166 | 0.0237 | +0.0008 [+0.0005, +0.0012] | 0.0367 | 0.0303 | 0.0515 | 0.1022 |
| `t0_trustrec` | 0.0167 | 0.0237 | +0.0009 [+0.0005, +0.0012] | 0.0367 | 0.0305 | 0.0513 | 0.1021 |
| `b5_recent_popularity` (30d) | 0.0160 | 0.0229 | — | 0.0359 | 0.0299 | 0.0504 | 0.1011 |
| `b3_ppr` | 0.0110 | 0.0160 | -0.0069 [-0.0081, -0.0057] | 0.0234 | 0.0153 | 0.0305 | 0.0583 |
| `b2_bpr_mf` (seed 7) | 0.0098 | 0.0146 | -0.0083 [-0.0095, -0.0072] | 0.0220 | 0.0137 | 0.0285 | 0.0565 |
| `b0_most_popular` | 0.0098 | 0.0146 | -0.0083 [-0.0095, -0.0072] | 0.0221 | 0.0137 | 0.0284 | 0.0566 |
| `b1_item_knn` | 0.0095 | 0.0142 | -0.0087 [-0.0099, -0.0076] | 0.0211 | 0.0132 | 0.0274 | 0.0536 |

### Full-catalog `t1` context (`video_games-full-d6c4efeb74aa`, 61,775 users, separate table per ADR-0022)

Metrics: `reports/generated/t6-4-video-games-t1-adr0017.json` (SHA-256 `0eb9243adada6d369923b4465cbaacf0b888756f464d343cab6b4972e5880acb`), zero exclusions.

| Model | NDCG@5 | NDCG@10 | Diff NDCG@10 vs B5 [95% CI] | NDCG@20 | Recall@5 | Recall@10 | Recall@20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `h0_fixed_hybrid` (ADR-0017) | 0.1006 | **0.1071** | +0.0007 [+0.0005, +0.0009] | 0.1258 | 0.1371 | **0.1574** | 0.2285 |
| `h0_no_aspect` | 0.1006 | 0.1070 | +0.0006 [+0.0004, +0.0007] | 0.1256 | 0.1369 | 0.1570 | 0.2281 |
| `t0_trustrec` (ADR-0017) | 0.1004 | 0.1068 | +0.0004 [+0.0003, +0.0005] | 0.1254 | 0.1366 | 0.1569 | 0.2279 |
| `b5_recent_popularity` (60d) | 0.1002 | 0.1064 | — | 0.1252 | 0.1362 | 0.1557 | 0.2276 |
| `b3_ppr` | 0.0244 | 0.0284 | -0.0780 [-0.0803, -0.0759] | 0.0344 | 0.0385 | 0.0512 | 0.0753 |
| `b0_most_popular` | 0.0232 | 0.0268 | -0.0796 [-0.0818, -0.0774] | 0.0326 | 0.0374 | 0.0492 | 0.0724 |
| `b2_bpr_mf` (seed 7) | 0.0231 | 0.0264 | -0.0800 [-0.0822, -0.0778] | 0.0324 | 0.0374 | 0.0484 | 0.0725 |
| `b1_item_knn` | 0.0222 | 0.0256 | -0.0808 [-0.0831, -0.0786] | 0.0310 | 0.0354 | 0.0466 | 0.0686 |

## Limits

- 86.87% (`410,950` of `473,070`) of game-only recommendations go to users without positive pre-cutoff history; their claims describe the recommended game rather than personal fit.
- `deepseek-v4-pro` audit scores measure cross-vendor LLM agreement (`LLM agreement, not human judgment or ground truth`), while manual human spot checks use the exported CSV at `reports/generated/t7-5-human-check-sample.csv`.
- Raw Amazon reviews, explanation/verification caches, demo bundles, and `game_independent_audit` (containing sampled review texts) remain external outside Git (`copy: false` for the judge JSON inside `configs/report_bundle.json`).
