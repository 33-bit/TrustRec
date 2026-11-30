from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_demo_bundle_generates_validated_bundle_and_human_check(tmp_path: Path) -> None:
    from app.demo import load_demo_bundle
    from scripts.build_demo_bundle import build_demo_bundle

    cutoff = "2020-08-31T22:46:09+00:00"
    pre_ts = int(datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000)

    fit_path = tmp_path / "fit.parquet"
    pq.write_table(
        pa.table(
            {
                "review_id": ["r1", "r2", "r3", "r4", "r5"],
                "user_id": ["u_warm", "u_other", "u_other", "u_warm2", "u_other2"],
                "item_id": ["i_hist", "i_hist", "i_rec1", "i_rec2", "i_rec1"],
                "rating": [5.0, 5.0, 5.0, 4.0, 5.0],
                "timestamp": [pre_ts, pre_ts + 1, pre_ts + 2, pre_ts + 3, pre_ts + 4],
            }
        ),
        fit_path,
    )
    meta_path = tmp_path / "meta.parquet"
    pq.write_table(
        pa.table(
            {
                "item_id": ["i_hist", "i_rec1", "i_rec2"],
                "title": ["History Game", "Recommended Game 1", "Recommended Game 2"],
            }
        ),
        meta_path,
    )
    texts_path = tmp_path / "texts.parquet"
    pq.write_table(
        pa.table(
            {
                "review_id": ["r1", "r2", "r3", "r4", "r5"],
                "text": [
                    "Great controls and fast combat.",
                    "Solid game overall.",
                    "Great combat gameplay! Frame drops happen sometimes.",
                    "Nice story but short.",
                    "Awesome gameplay loop.",
                ],
            }
        ),
        texts_path,
    )
    manifest_path = tmp_path / "snapshot.json"
    manifest_path.write_text(
        json.dumps(
            {
                "snapshot_id": "snap-test-games",
                "dataset_hash": "a" * 64,
                "cutoffs": {"t0": "2019-01-01T00:00:00+00:00", "t1": cutoff},
                "artifact_paths": {
                    "fit_interactions": str(fit_path),
                    "item_metadata": str(meta_path),
                    "review_texts": str(texts_path),
                },
                "artifact_sha256": {
                    "fit_interactions": _sha256(fit_path),
                    "item_metadata": _sha256(meta_path),
                    "review_texts": _sha256(texts_path),
                },
            }
        ),
        encoding="utf-8",
    )

    evidence_path = tmp_path / "evidence.jsonl"
    evidence_rows = [
        {
            "review_id": "r1",
            "item_id": "i_hist",
            "author_id": "u_warm",
            "timestamp": pre_ts,
            "aspect": "gameplay",
            "sentiment": "positive",
            "sentiment_score": 1.0,
            "confidence": 0.9,
        },
        {
            "review_id": "r3",
            "item_id": "i_rec1",
            "author_id": "u_other",
            "timestamp": pre_ts + 2,
            "aspect": "gameplay",
            "sentiment": "positive",
            "sentiment_score": 1.0,
            "confidence": 0.9,
        },
        {
            "review_id": "r5",
            "item_id": "i_rec1",
            "author_id": "u_other2",
            "timestamp": pre_ts + 4,
            "aspect": "gameplay",
            "sentiment": "negative",
            "sentiment_score": -1.0,
            "confidence": 0.8,
        },
    ]
    evidence_path.write_text(
        "\n".join(json.dumps(row) for row in evidence_rows) + "\n", encoding="utf-8"
    )

    exp_dir = tmp_path / "explanations"
    exp_dir.mkdir()
    (exp_dir / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "configuration_hash": "cfg-hash",
                "metrics": {
                    "recommendations": 4,
                    "users": 2,
                    "status_share": {"supported": 0.5, "insufficient_support": 0.5},
                    "status_by_history_slice": {},
                    "status_by_item_popularity": {},
                    "status_by_item_age": {},
                    "faithfulness": {"counts": {"all": {"tested": 1, "faithful": 1}}},
                },
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "claims.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "item_id": "i_rec1",
                        "aspect": "gameplay",
                        "status": "supported",
                        "sentiment_direction": "positive",
                        "positive_share": 0.75,
                        "support": 0.6,
                        "distinct_author_count": 6,
                        "display_verified": False,
                        "cited_evidence": [
                            {
                                "review_id": "r3",
                                "sentiment": "positive",
                                "start": 0,
                                "end": 22,
                                "text": "Great combat gameplay!",
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "item_id": "i_rec2",
                        "aspect": "story",
                        "status": "insufficient_support",
                        "sentiment_direction": "positive",
                        "positive_share": 1.0,
                        "support": 0.1,
                        "distinct_author_count": 1,
                        "refusal_reason": "fewer than 5 distinct authors",
                        "display_verified": False,
                        "cited_evidence": [],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (exp_dir / "recommendations.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "user_id": "u_warm",
                        "rank": 1,
                        "item_id": "i_rec1",
                        "score": 0.85,
                        "score_parts": {"graph": 0.4, "recency": 0.25, "aspect": 0.2},
                        "dominant_score_part": "graph",
                        "history_count": 1,
                        "status": "supported",
                        "aspect_in_score": True,
                        "claims": [
                            {
                                "aspect": "gameplay",
                                "status": "supported",
                                "sentiment_direction": "positive",
                                "positive_share": 0.75,
                                "score_contribution": 0.05,
                                "refusal_reason": None,
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "user_id": "u_warm",
                        "rank": 2,
                        "item_id": "i_rec2",
                        "score": 0.55,
                        "score_parts": {"graph": 0.1, "recency": 0.35, "aspect": 0.1},
                        "dominant_score_part": "recency",
                        "history_count": 1,
                        "status": "insufficient_support",
                        "aspect_in_score": True,
                        "claims": [
                            {
                                "aspect": "story",
                                "status": "insufficient_support",
                                "sentiment_direction": "positive",
                                "positive_share": 1.0,
                                "score_contribution": 0.01,
                                "refusal_reason": "fewer than 5 distinct authors",
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "user_id": "u_cold",
                        "rank": 1,
                        "item_id": "i_rec2",
                        "score": 10.0,
                        "score_parts": {"recent_popularity": 10.0},
                        "dominant_score_part": "recent_popularity",
                        "history_count": 0,
                        "status": "insufficient_support",
                        "aspect_in_score": False,
                        "claims": [
                            {
                                "aspect": "story",
                                "status": "insufficient_support",
                                "sentiment_direction": "positive",
                                "positive_share": 1.0,
                                "score_contribution": 0.0,
                                "refusal_reason": "fewer than 5 distinct authors",
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "user_id": "u_cold",
                        "rank": 2,
                        "item_id": "i_rec1",
                        "score": 8.0,
                        "score_parts": {"recent_popularity": 8.0},
                        "dominant_score_part": "recent_popularity",
                        "history_count": 0,
                        "status": "supported",
                        "aspect_in_score": False,
                        "claims": [
                            {
                                "aspect": "gameplay",
                                "status": "supported",
                                "sentiment_direction": "positive",
                                "positive_share": 0.75,
                                "score_contribution": 0.0,
                                "refusal_reason": None,
                            }
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    b5_path = tmp_path / "b5.jsonl"
    b5_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "user_id": "u_warm",
                        "ranked_item_ids": ["i_rec2", "i_rec1"],
                        "scores": [10.0, 8.0],
                    }
                ),
                json.dumps(
                    {
                        "user_id": "u_cold",
                        "ranked_item_ids": ["i_rec2", "i_rec1"],
                        "scores": [10.0, 8.0],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    h0_path = tmp_path / "h0.jsonl"
    h0_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "user_id": "u_warm",
                        "ranked_item_ids": ["i_rec1", "i_rec2"],
                        "scores": [0.85, 0.55],
                    }
                ),
                json.dumps(
                    {
                        "user_id": "u_cold",
                        "ranked_item_ids": ["i_rec2", "i_rec1"],
                        "scores": [10.0, 8.0],
                        "fallback_reason": "no_positive_history",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(
        json.dumps(
            {
                "run_id": "eval-test",
                "snapshot_id": "snap-test-games",
                "evaluation": {"eligible_users": 2},
                "bootstrap": {"reference_model": "b5_recent_popularity", "samples": 200},
                "models": {
                    "b5_recent_popularity": {"metrics": {"ndcg@10": 0.4, "recall@10": 0.5}},
                    "h0_fixed_hybrid": {"metrics": {"ndcg@10": 0.5, "recall@10": 0.6}},
                },
            }
        ),
        encoding="utf-8",
    )

    out_bundle = tmp_path / "bundle.json"
    human_csv = tmp_path / "human.csv"
    manifest = build_demo_bundle(
        manifest_path,
        evidence_path=evidence_path,
        explanations_dir=exp_dir,
        ranking_paths={"b5_recent_popularity": b5_path, "h0_fixed_hybrid": h0_path},
        evaluation_metrics_path=eval_path,
        output_path=out_bundle,
        export_human_check=human_csv,
        k=2,
    )

    bundle = load_demo_bundle(out_bundle)
    assert manifest["status"] == "complete"
    assert bundle.synthetic is False
    assert "u_warm" in bundle.users
    assert "u_cold" in bundle.users
    # Graph path u_warm -> i_hist -> (u_other) -> i_rec1 is found without exposing u_other.
    paths = bundle.graph_paths["u_warm"]["i_rec1"]
    assert len(paths) == 1
    assert paths[0].history_item_id == "i_hist"
    assert paths[0].shared_reviewers == 1
    assert "u_other" not in out_bundle.read_text(encoding="utf-8")
    assert "author_id" not in out_bundle.read_text(encoding="utf-8")

    with human_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["item_id"] == "i_rec1"
    assert rows[0]["passage_1_text"] == "Great combat gameplay!"


def test_build_demo_bundle_reads_verified_source_summary_and_audit_json(tmp_path: Path) -> None:
    import shutil

    from app.demo import claim_for_recommendation, load_demo_bundle
    from scripts.build_demo_bundle import build_demo_bundle

    base_dir = tmp_path / "base"
    cutoff = "2020-08-31T22:46:09+00:00"
    pre_ts = int(datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000)

    base_dir.mkdir(parents=True)
    fit_path = base_dir / "fit.parquet"
    pq.write_table(
        pa.table(
            {
                "review_id": ["r1", "r3"],
                "user_id": ["u_warm", "u_other"],
                "item_id": ["i_hist", "i_rec1"],
                "rating": [5.0, 5.0],
                "timestamp": [pre_ts, pre_ts + 2],
            }
        ),
        fit_path,
    )
    meta_path = base_dir / "meta.parquet"
    pq.write_table(
        pa.table(
            {"item_id": ["i_hist", "i_rec1"], "title": ["History Game", "Recommended Game 1"]}
        ),
        meta_path,
    )
    texts_path = base_dir / "texts.parquet"
    pq.write_table(
        pa.table(
            {
                "review_id": ["r1", "r3"],
                "text": ["Great controls.", "Great combat gameplay!"],
            }
        ),
        texts_path,
    )
    manifest_path = base_dir / "snapshot.json"
    manifest_path.write_text(
        json.dumps(
            {
                "snapshot_id": "snap-verified-games",
                "dataset_hash": "b" * 64,
                "cutoffs": {"t0": "2019-01-01T00:00:00+00:00", "t1": cutoff},
                "artifact_paths": {
                    "fit_interactions": str(fit_path),
                    "item_metadata": str(meta_path),
                    "review_texts": str(texts_path),
                },
                "artifact_sha256": {
                    "fit_interactions": _sha256(fit_path),
                    "item_metadata": _sha256(meta_path),
                    "review_texts": _sha256(texts_path),
                },
            }
        ),
        encoding="utf-8",
    )
    evidence_path = base_dir / "evidence.jsonl"
    evidence_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "review_id": "r1",
                        "item_id": "i_hist",
                        "author_id": "u_warm",
                        "timestamp": pre_ts,
                        "aspect": "gameplay",
                        "sentiment": "positive",
                        "sentiment_score": 1.0,
                        "confidence": 0.9,
                    }
                ),
                json.dumps(
                    {
                        "review_id": "r3",
                        "item_id": "i_rec1",
                        "author_id": "u_other",
                        "timestamp": pre_ts + 2,
                        "aspect": "gameplay",
                        "sentiment": "positive",
                        "sentiment_score": 1.0,
                        "confidence": 0.9,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    exp_dir = base_dir / "explanations_verified"
    exp_dir.mkdir()
    (exp_dir / "source_summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "configuration_hash": "cfg-verified-hash",
                "metrics": {
                    "recommendations": 1,
                    "users": 1,
                    "status_share": {"supported": 1.0},
                    "status_by_history_slice": {},
                    "status_by_item_popularity": {},
                    "status_by_item_age": {},
                    "faithfulness": {"counts": {"all": {"tested": 1, "faithful": 1}}},
                },
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "verifier": {
                    "model_id": "gpt-6.1-sol",
                    "prompt_version": "adr0020-passage-verify-batch-v1",
                    "temperature": 0,
                },
                "displayed_claims": 1,
                "displayed_claims_kept": 1,
                "views": 1,
                "views_kept": 1,
                "recommendation_status_share": {"supported": 1.0},
                "kept_by_direction": {"positive:kept": 1},
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "claims.jsonl").write_text(
        json.dumps(
            {
                "item_id": "i_rec1",
                "aspect": "gameplay",
                "status": "supported",
                "sentiment_direction": "positive",
                "positive_share": 1.0,
                "support": 0.8,
                "distinct_author_count": 6,
                "display_verified": True,
                "cited_evidence": [
                    {
                        "review_id": "r3",
                        "sentiment": "positive",
                        "start": 0,
                        "end": 22,
                        "text": "Great combat gameplay!",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (exp_dir / "recommendations.jsonl").write_text(
        json.dumps(
            {
                "user_id": "u_warm",
                "rank": 1,
                "item_id": "i_rec1",
                "score": 0.9,
                "score_parts": {"graph": 0.4, "recency": 0.3, "aspect": 0.2},
                "dominant_score_part": "graph",
                "history_count": 1,
                "status": "supported",
                "aspect_in_score": True,
                "claims": [
                    {
                        "aspect": "gameplay",
                        "status": "supported",
                        "sentiment_direction": "positive",
                        "positive_share": 1.0,
                        "score_contribution": 0.1,
                        "refusal_reason": None,
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ranking_row = json.dumps({"user_id": "u_warm", "ranked_item_ids": ["i_rec1"], "scores": [0.9]})
    b5_path = base_dir / "b5.jsonl"
    h0_path = base_dir / "h0.jsonl"
    b5_path.write_text(ranking_row + "\n", encoding="utf-8")
    h0_path.write_text(ranking_row + "\n", encoding="utf-8")
    eval_path = base_dir / "eval.json"
    eval_path.write_text(
        json.dumps(
            {
                "run_id": "eval-verified",
                "snapshot_id": "snap-verified-games",
                "evaluation": {"eligible_users": 1},
                "bootstrap": {"reference_model": "b5_recent_popularity", "samples": 50},
                "models": {
                    "b5_recent_popularity": {"metrics": {"ndcg@10": 0.4}},
                    "h0_fixed_hybrid": {"metrics": {"ndcg@10": 0.5}},
                },
            }
        ),
        encoding="utf-8",
    )
    audit_path = base_dir / "audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "result_kind": "LLM agreement, not human judgment or ground truth",
                "judge": {
                    "model_id": "deepseek-v4-pro",
                    "model_revision": "unavailable",
                    "prompt_version": "t7.3-claim-judge-v1",
                    "temperature": 0,
                    "seed": 7,
                },
                "sample": {"per_stratum": 1, "top_exposure": 1, "seed": 7, "claims": 1},
                "traceability": {"passages": 1, "traceable": 1},
                "summary": {"all_direction_strata": {"claims": 1, "claim_supported_derived": 1.0}},
                "rows": [{"cited_evidence": [{"text": "DO_NOT_LEAK_ROW_TEXT"}]}],
            }
        ),
        encoding="utf-8",
    )

    out_bundle = base_dir / "bundle.json"
    manifest = build_demo_bundle(
        manifest_path,
        evidence_path=evidence_path,
        explanations_dir=exp_dir,
        ranking_paths={"b5_recent_popularity": b5_path, "h0_fixed_hybrid": h0_path},
        evaluation_metrics_path=eval_path,
        output_path=out_bundle,
        audit_json_path=audit_path,
        k=1,
    )
    bundle = load_demo_bundle(out_bundle)
    claim = claim_for_recommendation(bundle, "u_warm", "i_rec1")
    assert claim is not None
    assert claim.display_verified is True
    assert claim.cited_evidence[0].verified is True
    assert bundle.configuration_hash == "cfg-verified-hash"
    assert bundle.evaluation_summary["verification"]["model_id"] == "gpt-6.1-sol"
    assert bundle.evaluation_summary["audit"]["judge"]["model_id"] == "deepseek-v4-pro"
    assert "rows" not in bundle.evaluation_summary["audit"]
    assert "DO_NOT_LEAK_ROW_TEXT" not in out_bundle.read_text(encoding="utf-8")
    assert "explanations_source_summary" in manifest["source_artifact_sha256"]
    assert "audit_json" in manifest["source_artifact_sha256"]
    shutil.rmtree(base_dir)
