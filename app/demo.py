"""Prepared-artifact service for the TrustRec Streamlit demo."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_BUNDLE_PATH = Path(__file__).with_name("demo_bundle.json")
SUPPORT_THRESHOLD = 0.25
SUPPORTED_SCHEMA_VERSION = 1
INTERACTIVE_COLD_ASPECT_WEIGHT = 0.2
CLAIM_STATUSES = {"supported", "insufficient_support", "unavailable"}
CLAIM_DIRECTIONS = {"positive", "negative", "conflicting", "neutral"}
EVIDENCE_ROLES = {"supporting", "opposing"}


class DemoValidationError(ValueError):
    """Raised when a prepared demo bundle does not meet the serving contract."""


def _required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DemoValidationError(f"{field_name} must be a non-empty string")
    return value


def _optional_text(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _required_text(value, field_name)


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise DemoValidationError(f"{field_name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise DemoValidationError(f"{field_name} must be numeric") from error
    if not math.isfinite(number):
        raise DemoValidationError(f"{field_name} must be finite")
    return number


def _non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DemoValidationError(f"{field_name} must be a non-negative integer")
    return value


def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DemoValidationError(f"{field_name} must be a positive integer")
    return value


def _timestamp_text(value: Any, field_name: str) -> str:
    timestamp = _required_text(value, field_name)
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as error:
        raise DemoValidationError(f"{field_name} must be an ISO timestamp") from error
    if parsed.tzinfo is None:
        raise DemoValidationError(f"{field_name} must include a timezone")
    return timestamp


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DemoValidationError(f"{field_name} must be an object")
    return value


def _number_map(value: Any, field_name: str) -> dict[str, float]:
    source = _mapping(value, field_name)
    result: dict[str, float] = {}
    for key, raw_value in source.items():
        name = _required_text(key, f"{field_name} key")
        result[name] = _finite_number(raw_value, f"{field_name}.{name}")
    return result


def _non_negative_number_map(value: Mapping[str, Any], field_name: str) -> dict[str, float]:
    result = _number_map(value, field_name)
    if any(number < 0.0 for number in result.values()):
        raise DemoValidationError(f"{field_name} values must be non-negative")
    return result


@dataclass(frozen=True)
class DemoUser:
    """One prepared user and learned aspect preferences."""

    user_id: str
    history_count: int
    history_item_ids: tuple[str, ...]
    learned_aspect_weights: Mapping[str, float]

    def __post_init__(self) -> None:
        _required_text(self.user_id, "user_id")
        _non_negative_int(self.history_count, "history_count")
        if len(self.history_item_ids) != len(set(self.history_item_ids)):
            raise DemoValidationError("history_item_ids must be unique")
        for item_id in self.history_item_ids:
            _required_text(item_id, "history item_id")
        weights = _non_negative_number_map(self.learned_aspect_weights, "learned_aspect_weights")
        if not weights or sum(weights.values()) <= 0.0:
            raise DemoValidationError("learned_aspect_weights must contain positive mass")
        object.__setattr__(self, "learned_aspect_weights", weights)


@dataclass(frozen=True)
class DemoItem:
    """One item with aspect scores used by the temporary priority control."""

    item_id: str
    title: str
    key_aspects: tuple[str, ...]
    aspect_scores: Mapping[str, float]

    def __post_init__(self) -> None:
        _required_text(self.item_id, "item_id")
        _required_text(self.title, "title")
        if len(self.key_aspects) != len(set(self.key_aspects)):
            raise DemoValidationError("key_aspects must be unique")
        for aspect in self.key_aspects:
            _required_text(aspect, "key aspect")
        scores = _number_map(self.aspect_scores, "aspect_scores")
        if any(score < 0.0 or score > 1.0 for score in scores.values()):
            raise DemoValidationError("aspect_scores must be between 0 and 1")
        if not scores:
            raise DemoValidationError("aspect_scores must not be empty")
        object.__setattr__(self, "aspect_scores", scores)


@dataclass(frozen=True)
class DemoRanking:
    """One prepared model score for one candidate item."""

    item_id: str
    rank: int
    total_score: float
    component_scores: Mapping[str, float]
    aspect_weight: float = 0.0
    support: float = 0.0
    aspect_in_score: bool = True
    dominant_score_part: str | None = None
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        _required_text(self.item_id, "ranking item_id")
        _positive_int(self.rank, "ranking rank")
        total_score = _finite_number(self.total_score, "ranking total_score")
        component_scores = _number_map(self.component_scores, "component_scores")
        aspect_weight = _finite_number(self.aspect_weight, "aspect_weight")
        support = _finite_number(self.support, "support")
        if not 0.0 <= aspect_weight <= 1.0:
            raise DemoValidationError("aspect_weight must be between 0 and 1")
        if not 0.0 <= support <= 1.0:
            raise DemoValidationError("support must be between 0 and 1")
        if not isinstance(self.aspect_in_score, bool):
            raise DemoValidationError("aspect_in_score must be a boolean")
        dominant = _optional_text(self.dominant_score_part, "dominant_score_part")
        fallback = _optional_text(self.fallback_reason, "fallback_reason")
        object.__setattr__(self, "total_score", total_score)
        object.__setattr__(self, "component_scores", component_scores)
        object.__setattr__(self, "aspect_weight", aspect_weight)
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "dominant_score_part", dominant)
        object.__setattr__(self, "fallback_reason", fallback)


@dataclass(frozen=True)
class DemoEvidence:
    """One source passage that can be shown without reviewer identity."""

    item_id: str
    aspect: str
    review_id: str
    sentiment: str
    support: float
    text: str
    timestamp: str
    start: int | None = None
    end: int | None = None
    role: str | None = None
    verified: bool = False

    def __post_init__(self) -> None:
        for value, field_name in (
            (self.item_id, "evidence item_id"),
            (self.aspect, "evidence aspect"),
            (self.review_id, "evidence review_id"),
            (self.text, "evidence text"),
        ):
            _required_text(value, field_name)
        if self.sentiment not in {"positive", "negative", "neutral"}:
            raise DemoValidationError("evidence sentiment must be positive, negative, or neutral")
        support = _finite_number(self.support, "evidence support")
        if not 0.0 <= support <= 1.0:
            raise DemoValidationError("evidence support must be between 0 and 1")
        timestamp = _timestamp_text(self.timestamp, "evidence timestamp")
        if self.start is not None:
            _non_negative_int(self.start, "evidence start")
        if self.end is not None:
            _non_negative_int(self.end, "evidence end")
            if self.start is not None and self.end < self.start:
                raise DemoValidationError("evidence end must be >= start")
        if self.role is not None and self.role not in EVIDENCE_ROLES:
            raise DemoValidationError("evidence role must be supporting or opposing")
        if not isinstance(self.verified, bool):
            raise DemoValidationError("evidence verified must be a boolean")
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "timestamp", timestamp)

    def to_display(self) -> dict[str, Any]:
        """Return fields that are safe for the presenter view."""

        payload: dict[str, Any] = {
            "aspect": self.aspect,
            "review_id": self.review_id,
            "sentiment": self.sentiment,
            "support": self.support,
            "text": self.text,
            "timestamp": self.timestamp,
        }
        if self.role is not None:
            payload["role"] = self.role
        if self.verified:
            payload["verified"] = True
        return payload


@dataclass(frozen=True)
class DemoClaim:
    """One prepared explanation claim for a (user, item) recommendation."""

    item_id: str
    aspect: str
    status: str
    sentiment_direction: str
    positive_share: float | None
    support: float
    distinct_author_count: int
    score_contribution: float
    aspect_in_score: bool
    dominant_score_part: str | None
    refusal_reason: str | None
    display_verified: bool
    cited_evidence: tuple[DemoEvidence, ...] = ()

    def __post_init__(self) -> None:
        _required_text(self.item_id, "claim item_id")
        _required_text(self.aspect, "claim aspect")
        if self.status not in CLAIM_STATUSES:
            raise DemoValidationError(f"claim status is invalid: {self.status}")
        if self.sentiment_direction not in CLAIM_DIRECTIONS:
            raise DemoValidationError(
                f"claim sentiment_direction is invalid: {self.sentiment_direction}"
            )
        if self.positive_share is not None:
            share = _finite_number(self.positive_share, "claim positive_share")
            if not 0.0 <= share <= 1.0:
                raise DemoValidationError("claim positive_share must be between 0 and 1")
            object.__setattr__(self, "positive_share", share)
        support = _finite_number(self.support, "claim support")
        if not 0.0 <= support <= 1.0:
            raise DemoValidationError("claim support must be between 0 and 1")
        _non_negative_int(self.distinct_author_count, "claim distinct_author_count")
        contribution = _finite_number(self.score_contribution, "claim score_contribution")
        if not isinstance(self.aspect_in_score, bool):
            raise DemoValidationError("claim aspect_in_score must be a boolean")
        if not isinstance(self.display_verified, bool):
            raise DemoValidationError("claim display_verified must be a boolean")
        dominant = _optional_text(self.dominant_score_part, "claim dominant_score_part")
        refusal = _optional_text(self.refusal_reason, "claim refusal_reason")
        passages = tuple(self.cited_evidence)
        for passage in passages:
            if not isinstance(passage, DemoEvidence):
                raise DemoValidationError("claim cited_evidence must contain DemoEvidence items")
            if passage.item_id != self.item_id:
                raise DemoValidationError("claim cited_evidence item_id must match claim item_id")
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "score_contribution", contribution)
        object.__setattr__(self, "dominant_score_part", dominant)
        object.__setattr__(self, "refusal_reason", refusal)
        object.__setattr__(self, "cited_evidence", passages)


@dataclass(frozen=True)
class DemoGraphPath:
    """One aggregated 3-hop user -> history item -> co-reviewers -> item path."""

    user_id: str
    item_id: str
    history_item_id: str
    history_item_title: str
    shared_reviewers: int
    weight: float

    def __post_init__(self) -> None:
        _required_text(self.user_id, "graph_path user_id")
        _required_text(self.item_id, "graph_path item_id")
        _required_text(self.history_item_id, "graph_path history_item_id")
        _required_text(self.history_item_title, "graph_path history_item_title")
        _positive_int(self.shared_reviewers, "graph_path shared_reviewers")
        weight = _finite_number(self.weight, "graph_path weight")
        if weight <= 0.0:
            raise DemoValidationError("graph_path weight must be positive")
        object.__setattr__(self, "weight", weight)


@dataclass(frozen=True)
class DemoMetric:
    """One prepared metric row shown by the demo."""

    metric: str
    value: float
    split_role: str
    run_id: str
    model_id: str
    model_hash: str

    def __post_init__(self) -> None:
        for value, field_name in (
            (self.metric, "metric"),
            (self.split_role, "split_role"),
            (self.run_id, "run_id"),
            (self.model_id, "model_id"),
            (self.model_hash, "model_hash"),
        ):
            _required_text(value, field_name)
        object.__setattr__(self, "value", _finite_number(self.value, "metric value"))


@dataclass(frozen=True)
class DemoBundle:
    """Validated records used by one demo process."""

    schema_version: int
    snapshot_id: str
    dataset_hash: str
    cutoff_timestamp: str
    configuration_hash: str
    model_hashes: Mapping[str, str]
    users: Mapping[str, DemoUser]
    items: Mapping[str, DemoItem]
    rankings: Mapping[str, Mapping[str, tuple[DemoRanking, ...]]]
    evidence: tuple[DemoEvidence, ...]
    metrics: tuple[DemoMetric, ...]
    synthetic: bool = False
    baseline_model_id: str = "b0_most_popular"
    default_model_id: str = "t0_trustrec"
    claims: Mapping[str, Mapping[str, DemoClaim]] = field(default_factory=dict)
    graph_paths: Mapping[str, Mapping[str, tuple[DemoGraphPath, ...]]] = field(default_factory=dict)
    evaluation_summary: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DemoLoadResult:
    """Bundle plus fallback information for the Streamlit view."""

    bundle: DemoBundle
    used_fallback: bool
    load_error: str | None = None


@dataclass(frozen=True)
class DemoRecommendation:
    """One ranked item with display-ready score and explanation fields."""

    model_id: str
    item_id: str
    title: str
    rank: int
    total_score: float
    score_parts: Mapping[str, float]
    aspect_scores: Mapping[str, float]
    support: float
    learned_aspect_weights: Mapping[str, float]
    temporary_priorities: Mapping[str, float]
    effective_aspect_weights: Mapping[str, float]
    evidence_state: str
    claim: DemoClaim | None = None
    aspect_in_score: bool = True
    dominant_score_part: str | None = None
    fallback_reason: str | None = None
    graph_paths: tuple[DemoGraphPath, ...] = ()
    personalized_by_priorities: bool = False


def _parse_user(source: Mapping[str, Any]) -> DemoUser:
    history = source.get("history_item_ids", [])
    if not isinstance(history, list):
        raise DemoValidationError("history_item_ids must be a list")
    return DemoUser(
        user_id=_required_text(source.get("user_id"), "user_id"),
        history_count=source.get("history_count"),
        history_item_ids=tuple(_required_text(value, "history item_id") for value in history),
        learned_aspect_weights=_number_map(
            source.get("learned_aspect_weights"), "learned_aspect_weights"
        ),
    )


def _parse_item(source: Mapping[str, Any]) -> DemoItem:
    key_aspects = source.get("key_aspects", [])
    if not isinstance(key_aspects, list):
        raise DemoValidationError("key_aspects must be a list")
    return DemoItem(
        item_id=_required_text(source.get("item_id"), "item_id"),
        title=_required_text(source.get("title"), "title"),
        key_aspects=tuple(_required_text(value, "key aspect") for value in key_aspects),
        aspect_scores=_number_map(source.get("aspect_scores"), "aspect_scores"),
    )


def _parse_ranking(source: Mapping[str, Any]) -> DemoRanking:
    return DemoRanking(
        item_id=_required_text(source.get("item_id"), "ranking item_id"),
        rank=source.get("rank"),
        total_score=source.get("total_score"),
        component_scores=_number_map(source.get("component_scores"), "component_scores"),
        aspect_weight=source.get("aspect_weight", 0.0),
        support=source.get("support", 0.0),
        aspect_in_score=source.get("aspect_in_score", True),
        dominant_score_part=source.get("dominant_score_part"),
        fallback_reason=source.get("fallback_reason"),
    )


def _parse_evidence(source: Mapping[str, Any]) -> DemoEvidence:
    return DemoEvidence(
        item_id=_required_text(source.get("item_id"), "evidence item_id"),
        aspect=_required_text(source.get("aspect"), "evidence aspect"),
        review_id=_required_text(source.get("review_id"), "evidence review_id"),
        sentiment=_required_text(source.get("sentiment"), "evidence sentiment"),
        support=source.get("support"),
        text=_required_text(source.get("text"), "evidence text"),
        timestamp=_timestamp_text(source.get("timestamp"), "evidence timestamp"),
        start=source.get("start"),
        end=source.get("end"),
        role=source.get("role"),
        verified=source.get("verified", False),
    )


def _parse_claim(source: Mapping[str, Any]) -> DemoClaim:
    cited_raw = source.get("cited_evidence", [])
    if not isinstance(cited_raw, list):
        raise DemoValidationError("claim cited_evidence must be a list")
    cited = tuple(_parse_evidence(_mapping(row, "claim cited_evidence row")) for row in cited_raw)
    return DemoClaim(
        item_id=_required_text(source.get("item_id"), "claim item_id"),
        aspect=_required_text(source.get("aspect"), "claim aspect"),
        status=_required_text(source.get("status"), "claim status"),
        sentiment_direction=_required_text(
            source.get("sentiment_direction"), "claim sentiment_direction"
        ),
        positive_share=source.get("positive_share"),
        support=source.get("support", 0.0),
        distinct_author_count=source.get("distinct_author_count", 0),
        score_contribution=source.get("score_contribution", 0.0),
        aspect_in_score=source.get("aspect_in_score", True),
        dominant_score_part=source.get("dominant_score_part"),
        refusal_reason=source.get("refusal_reason"),
        display_verified=source.get("display_verified", False),
        cited_evidence=cited,
    )


def _parse_graph_path(source: Mapping[str, Any]) -> DemoGraphPath:
    return DemoGraphPath(
        user_id=_required_text(source.get("user_id"), "graph_path user_id"),
        item_id=_required_text(source.get("item_id"), "graph_path item_id"),
        history_item_id=_required_text(source.get("history_item_id"), "graph_path history_item_id"),
        history_item_title=_required_text(
            source.get("history_item_title"), "graph_path history_item_title"
        ),
        shared_reviewers=source.get("shared_reviewers"),
        weight=source.get("weight"),
    )


def _parse_metric(source: Mapping[str, Any]) -> DemoMetric:
    return DemoMetric(
        metric=_required_text(source.get("metric"), "metric"),
        value=source.get("value"),
        split_role=_required_text(source.get("split_role"), "split_role"),
        run_id=_required_text(source.get("run_id"), "run_id"),
        model_id=_required_text(source.get("model_id"), "model_id"),
        model_hash=_required_text(source.get("model_hash"), "model_hash"),
    )


def _parse_bundle(payload: Mapping[str, Any]) -> DemoBundle:
    schema_version = payload.get("schema_version")
    if schema_version != SUPPORTED_SCHEMA_VERSION:
        raise DemoValidationError(f"schema_version must be {SUPPORTED_SCHEMA_VERSION}")
    snapshot_id = _required_text(payload.get("snapshot_id"), "snapshot_id")
    dataset_hash = _required_text(payload.get("dataset_hash"), "dataset_hash")
    cutoff_timestamp = _timestamp_text(payload.get("cutoff_timestamp"), "cutoff_timestamp")
    configuration_hash = _required_text(payload.get("configuration_hash"), "configuration_hash")

    model_hashes_source = _mapping(payload.get("model_hashes"), "model_hashes")
    model_hashes = {
        _required_text(model_id, "model hash key"): _required_text(model_hash, "model hash")
        for model_id, model_hash in model_hashes_source.items()
    }
    if not model_hashes:
        raise DemoValidationError("model_hashes must not be empty")

    users_source = payload.get("users")
    if not isinstance(users_source, list) or not users_source:
        raise DemoValidationError("users must be a non-empty list")
    users: dict[str, DemoUser] = {}
    for raw_user in users_source:
        user = _parse_user(_mapping(raw_user, "user"))
        if user.user_id in users:
            raise DemoValidationError("users must have unique user_id values")
        users[user.user_id] = user

    items_source = payload.get("items")
    if not isinstance(items_source, list) or not items_source:
        raise DemoValidationError("items must be a non-empty list")
    items: dict[str, DemoItem] = {}
    for raw_item in items_source:
        item = _parse_item(_mapping(raw_item, "item"))
        if item.item_id in items:
            raise DemoValidationError("items must have unique item_id values")
        items[item.item_id] = item

    rankings_source = _mapping(payload.get("rankings"), "rankings")
    rankings: dict[str, dict[str, tuple[DemoRanking, ...]]] = {}
    for raw_model_id, raw_model_users in rankings_source.items():
        model_id = _required_text(raw_model_id, "ranking model_id")
        model_users_source = _mapping(raw_model_users, f"rankings.{model_id}")
        model_users: dict[str, tuple[DemoRanking, ...]] = {}
        for raw_user_id, raw_rows in model_users_source.items():
            user_id = _required_text(raw_user_id, "ranking user_id")
            if user_id not in users:
                raise DemoValidationError(f"ranking user_id is unknown: {user_id}")
            if not isinstance(raw_rows, list) or not raw_rows:
                raise DemoValidationError(f"rankings.{model_id}.{user_id} must be a non-empty list")
            rows = tuple(_parse_ranking(_mapping(row, "ranking row")) for row in raw_rows)
            item_ids = [row.item_id for row in rows]
            if len(item_ids) != len(set(item_ids)):
                raise DemoValidationError("ranking item IDs must be unique")
            if any(item_id not in items for item_id in item_ids):
                raise DemoValidationError("ranking item_id is not present in items")
            ranks = sorted(row.rank for row in rows)
            if ranks != list(range(1, len(rows) + 1)):
                raise DemoValidationError("ranking ranks must be contiguous and one-based")
            model_users[user_id] = rows
        rankings[model_id] = model_users
    if not rankings:
        raise DemoValidationError("rankings must not be empty")
    unknown_models = set(rankings) - set(model_hashes)
    if unknown_models:
        raise DemoValidationError("model_hashes is missing a ranking model")

    evidence_source = payload.get("evidence", [])
    if not isinstance(evidence_source, list):
        raise DemoValidationError("evidence must be a list")
    evidence = tuple(_parse_evidence(_mapping(row, "evidence row")) for row in evidence_source)
    if any(row.item_id not in items for row in evidence):
        raise DemoValidationError("evidence item_id is not present in items")

    metrics_source = payload.get("metrics", [])
    if not isinstance(metrics_source, list):
        raise DemoValidationError("metrics must be a list")
    metrics = tuple(_parse_metric(_mapping(row, "metric row")) for row in metrics_source)

    synthetic = payload.get("synthetic", False)
    if not isinstance(synthetic, bool):
        raise DemoValidationError("synthetic must be a boolean")

    default_baseline = (
        "b5_recent_popularity" if "b5_recent_popularity" in rankings else "b0_most_popular"
    )
    baseline_model_id = _optional_text(payload.get("baseline_model_id"), "baseline_model_id")
    baseline_model_id = baseline_model_id or default_baseline
    if baseline_model_id not in rankings:
        baseline_model_id = next(iter(rankings))

    fallback_default = "h0_fixed_hybrid" if "h0_fixed_hybrid" in rankings else "t0_trustrec"
    default_model_id = _optional_text(payload.get("default_model_id"), "default_model_id")
    default_model_id = default_model_id or fallback_default
    if default_model_id not in rankings:
        default_model_id = next(iter(rankings))

    claims_source = payload.get("claims", {})
    if not isinstance(claims_source, Mapping):
        raise DemoValidationError("claims must be an object")
    claims: dict[str, dict[str, DemoClaim]] = {}
    for raw_user_id, raw_items in claims_source.items():
        user_id = _required_text(raw_user_id, "claims user_id")
        if user_id not in users:
            raise DemoValidationError(f"claims user_id is unknown: {user_id}")
        user_claims_source = _mapping(raw_items, f"claims.{user_id}")
        user_claims: dict[str, DemoClaim] = {}
        for raw_item_id, raw_claim in user_claims_source.items():
            item_id = _required_text(raw_item_id, "claims item_id")
            if item_id not in items:
                raise DemoValidationError(f"claims item_id is not present in items: {item_id}")
            claim = _parse_claim(_mapping(raw_claim, f"claims.{user_id}.{item_id}"))
            if claim.item_id != item_id:
                raise DemoValidationError("claim item_id does not match map key")
            user_claims[item_id] = claim
        claims[user_id] = user_claims

    graph_paths_source = payload.get("graph_paths", {})
    if not isinstance(graph_paths_source, Mapping):
        raise DemoValidationError("graph_paths must be an object")
    graph_paths: dict[str, dict[str, tuple[DemoGraphPath, ...]]] = {}
    for raw_user_id, raw_items in graph_paths_source.items():
        user_id = _required_text(raw_user_id, "graph_paths user_id")
        if user_id not in users:
            raise DemoValidationError(f"graph_paths user_id is unknown: {user_id}")
        user_paths_source = _mapping(raw_items, f"graph_paths.{user_id}")
        user_paths: dict[str, tuple[DemoGraphPath, ...]] = {}
        for raw_item_id, raw_list in user_paths_source.items():
            item_id = _required_text(raw_item_id, "graph_paths item_id")
            if item_id not in items:
                raise DemoValidationError(f"graph_paths item_id is not present in items: {item_id}")
            if not isinstance(raw_list, list):
                raise DemoValidationError(f"graph_paths.{user_id}.{item_id} must be a list")
            parsed_paths = tuple(
                _parse_graph_path(_mapping(row, "graph_path row")) for row in raw_list
            )
            for path in parsed_paths:
                if path.user_id != user_id or path.item_id != item_id:
                    raise DemoValidationError("graph_path user_id/item_id does not match map key")
            user_paths[item_id] = parsed_paths
        graph_paths[user_id] = user_paths

    evaluation_summary = payload.get("evaluation_summary", {})
    if not isinstance(evaluation_summary, Mapping):
        raise DemoValidationError("evaluation_summary must be an object")

    return DemoBundle(
        schema_version=schema_version,
        snapshot_id=snapshot_id,
        dataset_hash=dataset_hash,
        cutoff_timestamp=cutoff_timestamp,
        configuration_hash=configuration_hash,
        model_hashes=model_hashes,
        users=users,
        items=items,
        rankings=rankings,
        evidence=evidence,
        metrics=metrics,
        synthetic=synthetic,
        baseline_model_id=baseline_model_id,
        default_model_id=default_model_id,
        claims=claims,
        graph_paths=graph_paths,
        evaluation_summary=dict(evaluation_summary),
    )


def load_demo_bundle(path: Path) -> DemoBundle:
    """Read and validate one prepared demo bundle."""

    bundle_path = Path(path)
    try:
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise DemoValidationError(f"demo bundle does not exist: {bundle_path}") from error
    except OSError as error:
        raise DemoValidationError(f"demo bundle cannot be read: {bundle_path}") from error
    except json.JSONDecodeError as error:
        raise DemoValidationError(f"demo bundle is not valid JSON: {bundle_path}") from error
    return _parse_bundle(_mapping(payload, "demo bundle"))


def load_demo_bundle_with_fallback(configured_path: Path | None = None) -> DemoLoadResult:
    """Load a configured bundle and use the checked-in fixture after a load error."""

    configured_value = configured_path
    if configured_value is None:
        environment_value = os.environ.get("TRUSTREC_DEMO_BUNDLE", "").strip()
        configured_value = Path(environment_value) if environment_value else None
    if configured_value is None:
        return DemoLoadResult(
            bundle=load_demo_bundle(DEFAULT_BUNDLE_PATH),
            used_fallback=True,
            load_error="no external demo bundle configured",
        )
    try:
        return DemoLoadResult(bundle=load_demo_bundle(configured_value), used_fallback=False)
    except DemoValidationError as error:
        fallback = load_demo_bundle(DEFAULT_BUNDLE_PATH)
        return DemoLoadResult(bundle=fallback, used_fallback=True, load_error=str(error))


def evidence_for_item(bundle: DemoBundle, item_id: str) -> tuple[DemoEvidence, ...]:
    """Return source passages for one item in stable order."""

    if item_id not in bundle.items:
        raise DemoValidationError(f"unknown item_id: {item_id}")
    return tuple(
        sorted(
            (row for row in bundle.evidence if row.item_id == item_id),
            key=lambda row: (row.aspect, row.timestamp, row.review_id),
        )
    )


def claim_for_recommendation(bundle: DemoBundle, user_id: str, item_id: str) -> DemoClaim | None:
    """Return the prepared claim for a (user, item) recommendation if available."""

    return bundle.claims.get(user_id, {}).get(item_id)


def graph_paths_for_recommendation(
    bundle: DemoBundle, user_id: str, item_id: str
) -> tuple[DemoGraphPath, ...]:
    """Return aggregated 3-hop graph paths explaining why an item connects to user history."""

    return bundle.graph_paths.get(user_id, {}).get(item_id, ())


def evidence_state(rows: Sequence[DemoEvidence]) -> str:
    """Return the support state that the view must show."""

    if not rows:
        return "unavailable"
    sentiments = {row.sentiment for row in rows if row.support >= SUPPORT_THRESHOLD}
    if {"positive", "negative"} <= sentiments:
        return "conflicting"
    if max(row.support for row in rows) < SUPPORT_THRESHOLD:
        return "insufficient_support"
    return "supported"


def _claim_evidence_state(bundle: DemoBundle, user_id: str, item_id: str) -> str:
    claim = claim_for_recommendation(bundle, user_id, item_id)
    if claim is not None:
        if claim.status == "supported" and claim.sentiment_direction == "conflicting":
            return "conflicting"
        return claim.status
    return evidence_state(evidence_for_item(bundle, item_id))


def _effective_weights(
    learned: Mapping[str, float], priorities: Mapping[str, float]
) -> dict[str, float]:
    combined = dict(learned)
    for aspect, value in priorities.items():
        combined[aspect] = combined.get(aspect, 0.0) + value
    total = sum(combined.values())
    if total <= 0.0:
        return {aspect: 1.0 / len(combined) for aspect in combined}
    return {aspect: value / total for aspect, value in combined.items()}


def _weighted_aspect_score(
    aspect_scores: Mapping[str, float], weights: Mapping[str, float]
) -> float:
    relevant = {aspect: weight for aspect, weight in weights.items() if aspect in aspect_scores}
    total_weight = sum(relevant.values())
    if total_weight <= 0.0:
        return sum(aspect_scores.values()) / len(aspect_scores)
    return sum(aspect_scores[aspect] * weight for aspect, weight in relevant.items()) / total_weight


def _validated_priorities(
    priorities: Mapping[str, float] | None, known_aspects: set[str]
) -> dict[str, float]:
    if priorities is None:
        return {}
    if not isinstance(priorities, Mapping):
        raise DemoValidationError("priorities must be an object")
    result: dict[str, float] = {}
    for raw_aspect, raw_value in priorities.items():
        aspect = _required_text(raw_aspect, "priority aspect")
        if aspect not in known_aspects:
            raise DemoValidationError(f"unknown priority aspect: {aspect}")
        value = _finite_number(raw_value, f"priority.{aspect}")
        if value < 0.0:
            raise DemoValidationError("priority values must be non-negative")
        if value > 0.0:
            result[aspect] = value
    return result


def rank_recommendations(
    bundle: DemoBundle,
    *,
    user_id: str,
    model_id: str,
    k: int,
    priorities: Mapping[str, float] | None = None,
) -> tuple[DemoRecommendation, ...]:
    """Return prepared recommendations with optional temporary priorities."""

    if user_id not in bundle.users:
        raise DemoValidationError(f"unknown user_id: {user_id}")
    if model_id not in bundle.rankings:
        raise DemoValidationError(f"unknown model_id: {model_id}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise DemoValidationError("k must be a positive integer")
    model_rows = bundle.rankings[model_id].get(user_id)
    if model_rows is None:
        raise DemoValidationError(f"model has no ranking for user_id: {user_id}")
    user = bundle.users[user_id]
    known_aspects = set(user.learned_aspect_weights)
    for item in bundle.items.values():
        known_aspects.update(item.aspect_scores)
    validated_priorities = _validated_priorities(priorities, known_aspects)
    effective_weights = _effective_weights(user.learned_aspect_weights, validated_priorities)

    base_scores = [row.total_score for row in model_rows]
    min_base, max_base = min(base_scores), max(base_scores)
    span_base = max_base - min_base

    recommendations: list[DemoRecommendation] = []
    for row in model_rows:
        item = bundle.items[row.item_id]
        score_parts = dict(row.component_scores)
        total_score = row.total_score
        personalized_by_priorities = False
        if model_id in {"t0_trustrec", "h0_fixed_hybrid"} and (
            model_id == "t0_trustrec" or validated_priorities
        ):
            if row.aspect_weight > 0.0 and row.aspect_in_score:
                adjusted_aspect = _weighted_aspect_score(item.aspect_scores, effective_weights)
                original_aspect = score_parts.get("aspect", 0.0)
                score_parts["aspect"] = row.aspect_weight * adjusted_aspect
                total_score = row.total_score - original_aspect + score_parts["aspect"]
                personalized_by_priorities = bool(validated_priorities)
            elif model_id == "h0_fixed_hybrid" and not row.aspect_in_score and validated_priorities:
                # Interactive cold-start priority blending leaves learned weights untouched.
                norm_base = (row.total_score - min_base) / span_base if span_base > 0.0 else 0.5
                adjusted_aspect = _weighted_aspect_score(item.aspect_scores, effective_weights)
                interactive_aspect = INTERACTIVE_COLD_ASPECT_WEIGHT * adjusted_aspect
                score_parts["base_normalized"] = (1.0 - INTERACTIVE_COLD_ASPECT_WEIGHT) * norm_base
                score_parts["interactive_aspect"] = interactive_aspect
                total_score = score_parts["base_normalized"] + interactive_aspect
                personalized_by_priorities = True
        claim = claim_for_recommendation(bundle, user_id, item.item_id)
        recommendations.append(
            DemoRecommendation(
                model_id=model_id,
                item_id=item.item_id,
                title=item.title,
                rank=row.rank,
                total_score=total_score,
                score_parts=score_parts,
                aspect_scores=dict(item.aspect_scores),
                support=row.support,
                learned_aspect_weights=dict(user.learned_aspect_weights),
                temporary_priorities=dict(validated_priorities),
                effective_aspect_weights=dict(effective_weights),
                evidence_state=_claim_evidence_state(bundle, user_id, item.item_id),
                claim=claim,
                aspect_in_score=row.aspect_in_score,
                dominant_score_part=row.dominant_score_part,
                fallback_reason=row.fallback_reason,
                graph_paths=graph_paths_for_recommendation(bundle, user_id, item.item_id),
                personalized_by_priorities=personalized_by_priorities,
            )
        )
    if validated_priorities:
        recommendations.sort(key=lambda rec: (-rec.total_score, rec.item_id))
    else:
        recommendations.sort(key=lambda rec: (rec.rank, -rec.total_score, rec.item_id))
    return tuple(
        DemoRecommendation(
            model_id=recommendation.model_id,
            item_id=recommendation.item_id,
            title=recommendation.title,
            rank=index,
            total_score=recommendation.total_score,
            score_parts=recommendation.score_parts,
            aspect_scores=recommendation.aspect_scores,
            support=recommendation.support,
            learned_aspect_weights=recommendation.learned_aspect_weights,
            temporary_priorities=recommendation.temporary_priorities,
            effective_aspect_weights=recommendation.effective_aspect_weights,
            evidence_state=recommendation.evidence_state,
            claim=recommendation.claim,
            aspect_in_score=recommendation.aspect_in_score,
            dominant_score_part=recommendation.dominant_score_part,
            fallback_reason=recommendation.fallback_reason,
            graph_paths=recommendation.graph_paths,
            personalized_by_priorities=recommendation.personalized_by_priorities,
        )
        for index, recommendation in enumerate(recommendations[:k], start=1)
    )


def compare_rankings(
    before: Sequence[DemoRecommendation], after: Sequence[DemoRecommendation]
) -> tuple[str, ...]:
    """Return item IDs whose rank changed between two prepared views."""

    before_ranks = {recommendation.item_id: recommendation.rank for recommendation in before}
    after_ranks = {recommendation.item_id: recommendation.rank for recommendation in after}
    return tuple(
        item_id
        for item_id in sorted(set(before_ranks) & set(after_ranks))
        if before_ranks[item_id] != after_ranks[item_id]
    )


__all__ = [
    "DEFAULT_BUNDLE_PATH",
    "DemoBundle",
    "DemoClaim",
    "DemoEvidence",
    "DemoGraphPath",
    "DemoItem",
    "DemoLoadResult",
    "DemoMetric",
    "DemoRecommendation",
    "DemoUser",
    "DemoValidationError",
    "INTERACTIVE_COLD_ASPECT_WEIGHT",
    "SUPPORT_THRESHOLD",
    "claim_for_recommendation",
    "compare_rankings",
    "evidence_for_item",
    "evidence_state",
    "graph_paths_for_recommendation",
    "load_demo_bundle",
    "load_demo_bundle_with_fallback",
    "rank_recommendations",
]
