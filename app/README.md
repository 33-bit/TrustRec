# Demo Application

Run the demo with the real game-only Video Games bundle (once built under `artifacts/demo/`):

```bash
make demo-real
```

Or run directly with any prepared JSON bundle:

```bash
TRUSTREC_DEMO_BUNDLE=artifacts/demo/games_t1_demo_bundle.json streamlit run app/streamlit_app.py
```

Or run with the checked-in synthetic fallback:

```bash
make demo
```

## Building the real-data demo bundle

After running the game-only evaluation and explanation batch pipelines (`T8.1`), assemble `artifacts/demo/games_t1_demo_bundle.json`:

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

If the configured bundle is missing or invalid, the app loads the checked-in synthetic bundle at `app/demo_bundle.json` and shows a warning. The synthetic fallback supports the presenter flow, but its metric is synthetic and does not support a production result claim.

## Presenter flow

The sidebar accepts a snapshot, user, model, K, and temporary aspect priorities. Tab 1 shows the baseline and selected model rankings, score parts, rank changes, learned weights, claim direction and positive share, abstention refusal reasons, source review IDs, evidence text, support states, source timestamps, 3-hop PageRank graph paths, and lineage fields. Tab 2 displays the measured explanation coverage, faithfulness, and K=5/10/20 accuracy tables. Temporary priorities affect only the current view; learned user weights remain unchanged, and cold-start explanations are clearly marked as general game descriptions rather than personal reasons.

The app does not download raw data or fit a recommender, NLP model, or graph during a request. Use `streamlit.testing.v1.AppTest` for a local smoke run when the environment cannot bind a server port.

Five-minute sequence:

1. Select the low-history user (`1-2` reviews).
2. Show the baseline (`b5_recent_popularity`) and TrustRec (`h0_fixed_hybrid`) rankings and rank changes.
3. Open source evidence and 3-hop PageRank graph paths.
4. Select the mixed/missing-reason user to inspect trade-off passages and an abstained claim's `refusal_reason`.
5. Select the cold-start (`0` history) user to show the general-description warning, then adjust a temporary aspect priority slider to observe interactive re-ranking without changing learned weights.
6. Switch to Tab 2 (`Measured Results`) to show explanation coverage/faithfulness and the K=5/10/20 accuracy guardrail table.
