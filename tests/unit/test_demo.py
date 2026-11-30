"""Tests for the prepared-artifact Streamlit demo service."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURE_PATH = Path(__file__).parents[2] / "app" / "demo_bundle.json"


def _demo_api():
    try:
        from app.demo import (
            DemoValidationError,
            load_demo_bundle,
            load_demo_bundle_with_fallback,
        )
    except ModuleNotFoundError as error:
        pytest.fail(f"demo service is not implemented: {error}")
    return DemoValidationError, load_demo_bundle, load_demo_bundle_with_fallback


def test_demo_fixture_contains_the_five_minute_flow_records() -> None:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 1
    assert payload["snapshot_id"]
    assert payload["dataset_hash"]
    assert payload["cutoff_timestamp"]
    assert payload["configuration_hash"]
    assert payload["model_hashes"]
    assert len(payload["users"]) == 1
    assert payload["users"][0]["history_count"] <= 2
    assert set(payload["rankings"]) >= {"b0_most_popular", "t0_trustrec"}
    assert payload["evidence"]
    assert payload["metrics"]


def test_load_demo_bundle_returns_lineage_and_typed_records() -> None:
    _, load_demo_bundle, _ = _demo_api()

    bundle = load_demo_bundle(FIXTURE_PATH)

    assert bundle.snapshot_id == "video_games-full-d6c4efeb74aa"
    assert bundle.users["demo-user-low-history"].history_count == 2
    assert bundle.items["demo-item-a"].title == "Aperture Arcade"
    assert bundle.rankings["t0_trustrec"]["demo-user-low-history"]
    assert bundle.metrics[0].run_id == "t5-2-demo-run"


def test_load_demo_bundle_rejects_missing_dataset_hash(tmp_path: Path) -> None:
    DemoValidationError, load_demo_bundle, _ = _demo_api()
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    payload.pop("dataset_hash")
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(DemoValidationError, match="dataset_hash"):
        load_demo_bundle(path)


def test_load_demo_bundle_with_fallback_preserves_load_error(tmp_path: Path) -> None:
    _, _, load_demo_bundle_with_fallback = _demo_api()
    invalid_path = tmp_path / "missing.json"

    result = load_demo_bundle_with_fallback(invalid_path)

    assert result.used_fallback is True
    assert result.bundle.snapshot_id == "video_games-full-d6c4efeb74aa"
    assert result.load_error


def test_default_loader_marks_the_checked_in_bundle_as_synthetic(monkeypatch) -> None:
    _, _, load_demo_bundle_with_fallback = _demo_api()
    monkeypatch.delenv("TRUSTREC_DEMO_BUNDLE", raising=False)

    result = load_demo_bundle_with_fallback()

    assert result.used_fallback is True
    assert result.load_error == "no external demo bundle configured"


def _ranking_api():
    try:
        from app.demo import compare_rankings, load_demo_bundle, rank_recommendations
    except (ImportError, ModuleNotFoundError) as error:
        pytest.fail(f"ranking service is not implemented: {error}")
    return compare_rankings, load_demo_bundle, rank_recommendations


def test_rank_recommendations_returns_stable_baseline_and_applies_k() -> None:
    _, load_demo_bundle, rank_recommendations = _ranking_api()
    bundle = load_demo_bundle(FIXTURE_PATH)

    result = rank_recommendations(
        bundle,
        user_id="demo-user-low-history",
        model_id="b0_most_popular",
        k=2,
    )

    assert [item.item_id for item in result] == ["demo-item-a", "demo-item-c"]
    assert [item.rank for item in result] == [1, 2]


def test_rank_recommendations_keeps_learned_weights_separate_from_priorities() -> None:
    _, load_demo_bundle, rank_recommendations = _ranking_api()
    bundle = load_demo_bundle(FIXTURE_PATH)
    defaults = rank_recommendations(
        bundle,
        user_id="demo-user-low-history",
        model_id="t0_trustrec",
        k=3,
    )
    graphics_priority = rank_recommendations(
        bundle,
        user_id="demo-user-low-history",
        model_id="t0_trustrec",
        k=3,
        priorities={"graphics": 1.5},
    )

    assert [item.item_id for item in defaults] == ["demo-item-a", "demo-item-c", "demo-item-b"]
    assert [item.item_id for item in graphics_priority] == [
        "demo-item-b",
        "demo-item-a",
        "demo-item-c",
    ]
    assert defaults[0].learned_aspect_weights == graphics_priority[1].learned_aspect_weights
    assert defaults[0].temporary_priorities == {}
    assert graphics_priority[0].temporary_priorities == {"graphics": 1.5}
    assert defaults[0].score_parts["mf"] == graphics_priority[1].score_parts["mf"]
    assert defaults[0].score_parts["graph"] == graphics_priority[1].score_parts["graph"]

    changed = _ranking_api()[0](defaults, graphics_priority)
    assert changed == ("demo-item-a", "demo-item-b", "demo-item-c")


def _evidence_api():
    try:
        from app.demo import evidence_for_item, evidence_state, load_demo_bundle
    except (ImportError, ModuleNotFoundError) as error:
        pytest.fail(f"evidence service is not implemented: {error}")
    return evidence_for_item, evidence_state, load_demo_bundle


def test_evidence_states_cover_supported_conflicting_weak_and_unavailable() -> None:
    evidence_for_item, evidence_state, load_demo_bundle = _evidence_api()
    bundle = load_demo_bundle(FIXTURE_PATH)

    supported = evidence_for_item(bundle, "demo-item-a")
    conflicting = evidence_for_item(bundle, "demo-item-b")
    weak = evidence_for_item(bundle, "demo-item-c")

    assert evidence_state(supported) == "supported"
    assert evidence_state(conflicting) == "conflicting"
    assert evidence_state(weak) == "insufficient_support"
    assert evidence_state(()) == "unavailable"
    assert all("author_id" not in row.to_display() for row in conflicting)
    assert all("reviewer_id" not in row.to_display() for row in conflicting)


def test_evidence_for_item_uses_stable_source_order() -> None:
    evidence_for_item, _, load_demo_bundle = _evidence_api()
    bundle = load_demo_bundle(FIXTURE_PATH)

    rows = evidence_for_item(bundle, "demo-item-b")

    assert [row.review_id for row in rows] == ["demo-review-b1", "demo-review-b2"]
    assert rows[0].text == "The neon effects look sharp on a large screen."


def test_streamlit_view_exposes_main_entrypoint() -> None:
    try:
        from app.streamlit_app import main
    except (ImportError, ModuleNotFoundError) as error:
        pytest.fail(f"Streamlit demo entrypoint is not implemented: {error}")

    assert callable(main)


def test_real_style_bundle_claims_graph_paths_and_cold_start_priorities(tmp_path: Path) -> None:
    from app.demo import (
        claim_for_recommendation,
        graph_paths_for_recommendation,
        load_demo_bundle,
        rank_recommendations,
    )

    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    payload["synthetic"] = False
    payload["baseline_model_id"] = "b5_recent_popularity"
    payload["default_model_id"] = "h0_fixed_hybrid"
    payload["model_hashes"]["b5_recent_popularity"] = "b5-hash"
    payload["model_hashes"]["h0_fixed_hybrid"] = "h0-hash"
    payload["users"].append(
        {
            "user_id": "demo-user-cold",
            "history_count": 0,
            "history_item_ids": [],
            "learned_aspect_weights": {"gameplay": 0.6, "graphics": 0.25, "story": 0.15},
        }
    )
    payload["rankings"]["b5_recent_popularity"] = {
        "demo-user-low-history": payload["rankings"]["b0_most_popular"]["demo-user-low-history"],
        "demo-user-cold": payload["rankings"]["b0_most_popular"]["demo-user-low-history"],
    }
    payload["rankings"]["h0_fixed_hybrid"] = {
        "demo-user-low-history": [
            {
                "item_id": "demo-item-a",
                "rank": 1,
                "total_score": 0.72,
                "aspect_weight": 0.2,
                "support": 0.85,
                "aspect_in_score": True,
                "dominant_score_part": "recency",
                "component_scores": {"graph": 0.24, "recency": 0.30, "aspect": 0.18},
            },
            {
                "item_id": "demo-item-b",
                "rank": 2,
                "total_score": 0.68,
                "aspect_weight": 0.2,
                "support": 0.42,
                "aspect_in_score": True,
                "dominant_score_part": "graph",
                "component_scores": {"graph": 0.30, "recency": 0.26, "aspect": 0.12},
            },
            {
                "item_id": "demo-item-c",
                "rank": 3,
                "total_score": 0.60,
                "aspect_weight": 0.2,
                "support": 0.08,
                "aspect_in_score": True,
                "dominant_score_part": "recency",
                "component_scores": {"graph": 0.18, "recency": 0.28, "aspect": 0.14},
            },
        ],
        "demo-user-cold": [
            {
                "item_id": "demo-item-a",
                "rank": 1,
                "total_score": 100.0,
                "aspect_weight": 0.0,
                "support": 0.85,
                "aspect_in_score": False,
                "dominant_score_part": "recent_popularity",
                "fallback_reason": "no_positive_history",
                "component_scores": {"recent_popularity": 100.0},
            },
            {
                "item_id": "demo-item-c",
                "rank": 2,
                "total_score": 80.0,
                "aspect_weight": 0.0,
                "support": 0.08,
                "aspect_in_score": False,
                "dominant_score_part": "recent_popularity",
                "fallback_reason": "no_positive_history",
                "component_scores": {"recent_popularity": 80.0},
            },
            {
                "item_id": "demo-item-b",
                "rank": 3,
                "total_score": 78.0,
                "aspect_weight": 0.0,
                "support": 0.42,
                "aspect_in_score": False,
                "dominant_score_part": "recent_popularity",
                "fallback_reason": "no_positive_history",
                "component_scores": {"recent_popularity": 78.0},
            },
        ],
    }
    payload["claims"] = {
        "demo-user-low-history": {
            "demo-item-a": {
                "item_id": "demo-item-a",
                "aspect": "gameplay",
                "status": "supported",
                "sentiment_direction": "positive",
                "positive_share": 0.88,
                "support": 0.78,
                "distinct_author_count": 12,
                "score_contribution": 0.08,
                "aspect_in_score": True,
                "dominant_score_part": "recency",
                "refusal_reason": None,
                "display_verified": False,
                "cited_evidence": [
                    {
                        "item_id": "demo-item-a",
                        "aspect": "gameplay",
                        "review_id": "demo-review-a1",
                        "sentiment": "positive",
                        "support": 0.78,
                        "text": "The combat loop stays engaging after many hours.",
                        "timestamp": "2018-08-14T10:00:00+00:00",
                        "start": 0,
                        "end": 49,
                        "role": "supporting",
                        "verified": False,
                    }
                ],
            },
            "demo-item-b": {
                "item_id": "demo-item-b",
                "aspect": "graphics",
                "status": "supported",
                "sentiment_direction": "conflicting",
                "positive_share": 0.50,
                "support": 0.46,
                "distinct_author_count": 8,
                "score_contribution": 0.03,
                "aspect_in_score": True,
                "dominant_score_part": "graph",
                "refusal_reason": None,
                "display_verified": False,
                "cited_evidence": [],
            },
            "demo-item-c": {
                "item_id": "demo-item-c",
                "aspect": "story",
                "status": "insufficient_support",
                "sentiment_direction": "positive",
                "positive_share": 0.9,
                "support": 0.12,
                "distinct_author_count": 2,
                "score_contribution": 0.01,
                "aspect_in_score": True,
                "dominant_score_part": "recency",
                "refusal_reason": "fewer than 5 distinct authors",
                "display_verified": False,
                "cited_evidence": [],
            },
        }
    }
    payload["graph_paths"] = {
        "demo-user-low-history": {
            "demo-item-b": [
                {
                    "user_id": "demo-user-low-history",
                    "item_id": "demo-item-b",
                    "history_item_id": "demo-history-1",
                    "history_item_title": "Past Game 1",
                    "shared_reviewers": 7,
                    "weight": 0.025,
                }
            ]
        }
    }
    payload["evaluation_summary"] = {
        "explanations": {"recommendations": 100, "supported_share": 0.99},
        "accuracy": {"snapshot_id": "snap-games", "eligible_users": 10, "models": {}},
    }

    bundle_path = tmp_path / "real_style.json"
    bundle_path.write_text(json.dumps(payload), encoding="utf-8")
    bundle = load_demo_bundle(bundle_path)

    assert bundle.synthetic is False
    assert bundle.baseline_model_id == "b5_recent_popularity"
    assert bundle.default_model_id == "h0_fixed_hybrid"

    warm_default = rank_recommendations(
        bundle, user_id="demo-user-low-history", model_id="h0_fixed_hybrid", k=3
    )
    assert [r.item_id for r in warm_default] == ["demo-item-a", "demo-item-b", "demo-item-c"]
    assert warm_default[1].evidence_state == "conflicting"
    assert warm_default[2].evidence_state == "insufficient_support"
    assert warm_default[2].claim is not None
    assert warm_default[2].claim.refusal_reason == "fewer than 5 distinct authors"
    assert len(warm_default[1].graph_paths) == 1
    assert claim_for_recommendation(bundle, "demo-user-low-history", "demo-item-a") is not None
    assert len(graph_paths_for_recommendation(bundle, "demo-user-low-history", "demo-item-b")) == 1

    # Cold-start user keeps B5 base order by default, and re-ranks under temporary priorities
    # without mutating learned_aspect_weights.
    cold_default = rank_recommendations(
        bundle, user_id="demo-user-cold", model_id="h0_fixed_hybrid", k=3
    )
    assert [r.item_id for r in cold_default] == ["demo-item-a", "demo-item-c", "demo-item-b"]
    assert cold_default[0].aspect_in_score is False
    assert cold_default[0].personalized_by_priorities is False

    cold_graphics = rank_recommendations(
        bundle,
        user_id="demo-user-cold",
        model_id="h0_fixed_hybrid",
        k=3,
        priorities={"graphics": 2.0},
    )
    assert cold_graphics[0].personalized_by_priorities is True
    assert cold_graphics[0].learned_aspect_weights == cold_default[0].learned_aspect_weights
    assert cold_graphics[0].temporary_priorities == {"graphics": 2.0}
    assert [r.item_id for r in cold_graphics] == ["demo-item-a", "demo-item-b", "demo-item-c"]
    assert [r.item_id for r in cold_graphics] != [r.item_id for r in cold_default]
