"""Build a prepared DemoBundle JSON and manifest from real TrustRec batch outputs."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from trustrec.explanations.evidence import aggregate_evidence, build_user_aspect_weights
from trustrec.nlp.records import ASPECTS
from trustrec.recommenders.contracts import stable_model_hash, timestamp_value

try:
    from scripts.run_rankings_batch import (
        _load_manifest,
        _resolve_artifact,
        _sha256_file,
        _verified_hash,
    )
except ModuleNotFoundError:  # run as ``python scripts/build_demo_bundle.py``
    from run_rankings_batch import (  # type: ignore[no-redef]
        _load_manifest,
        _resolve_artifact,
        _sha256_file,
        _verified_hash,
    )

INTERACTIONS_BY_CUTOFF = {"t0": "train_interactions", "t1": "fit_interactions"}


def _iso_timestamp(value: Any) -> str:
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return dt.isoformat()
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value) / 1000.0, tz=UTC).isoformat()
    text = str(value)
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.isoformat()


def _parse_model_assignment(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("ranking must use MODEL_ID=PATH")
    model_id, path = value.split("=", 1)
    if not model_id.strip() or not path.strip():
        raise argparse.ArgumentTypeError("ranking must use MODEL_ID=PATH")
    return model_id.strip(), Path(path.strip())


def _select_showcase_users(
    explanations_by_user: Mapping[str, list[dict[str, Any]]],
    baseline_by_user: Mapping[str, list[str]],
    k: int,
) -> list[tuple[str, str]]:
    """Deterministically choose up to 4 showcase users covering the demo scenarios."""

    chosen: list[tuple[str, str]] = []
    used: set[str] = set()

    def _pick(role: str, candidates: list[tuple[tuple[Any, ...], str]]) -> None:
        for _, uid in sorted(candidates, key=lambda item: tuple(-x for x in item[0]) + (item[1],)):
            if uid not in used:
                used.add(uid)
                chosen.append((role, uid))
                return

    # 1. Low-history user (1-2) with rank change vs baseline and graph + aspect scores.
    low_candidates: list[tuple[tuple[Any, ...], str]] = []
    # 2. User with both a mixed (conflicting) claim and an insufficient_support claim.
    mixed_missing_candidates: list[tuple[tuple[Any, ...], str]] = []
    # 3. Cold-start new user (0 history) with varied supported claims.
    cold_candidates: list[tuple[tuple[Any, ...], str]] = []
    # 4. Active user (3-5 or >0) showcasing non-gameplay aspects or negative trade-offs.
    diverse_candidates: list[tuple[tuple[Any, ...], str]] = []

    check_n = min(5, k)
    for uid, rows in explanations_by_user.items():
        if not rows:
            continue
        history_count = int(rows[0]["history_count"])
        top_items = [row["item_id"] for row in rows[:k]]
        base_items = baseline_by_user.get(uid, [])[:k]
        rank_diff = sum(
            1
            for idx, item_id in enumerate(top_items[:check_n])
            if idx >= len(base_items) or base_items[idx] != item_id
        )
        claims = [row["claims"][0] for row in rows[:k] if row.get("claims")]
        supported_claims = [c for c in claims if c["status"] == "supported"]
        has_positive = any(c["sentiment_direction"] == "positive" for c in supported_claims)
        has_conflicting = any(c["sentiment_direction"] == "conflicting" for c in supported_claims)
        has_negative = any(c["sentiment_direction"] == "negative" for c in supported_claims)
        has_insufficient = any(row["status"] == "insufficient_support" for row in rows[:k])
        non_gameplay = sum(1 for c in supported_claims if c["aspect"] != "gameplay")
        distinct_aspects = len({c["aspect"] for c in supported_claims})
        has_graph = any(
            row.get("score_parts", {}).get("graph", 0.0) > 0.0 for row in rows[:check_n]
        )

        if 1 <= history_count <= 2 and rank_diff > 0 and has_positive:
            low_candidates.append(
                ((int(has_graph), rank_diff, distinct_aspects, len(supported_claims)), uid)
            )
        if history_count > 0 and (has_conflicting or has_insufficient):
            mixed_missing_candidates.append(
                (
                    (
                        int(has_conflicting and has_insufficient),
                        int(has_insufficient),
                        int(has_conflicting),
                        len(supported_claims),
                    ),
                    uid,
                )
            )
        if history_count == 0 and supported_claims:
            cold_candidates.append(
                ((distinct_aspects, int(has_conflicting), len(supported_claims)), uid)
            )
        if history_count >= 3 and (non_gameplay > 0 or has_negative):
            diverse_candidates.append(
                ((int(has_negative), non_gameplay, distinct_aspects, len(supported_claims)), uid)
            )

    _pick("low_history_rank_change", low_candidates)
    _pick("mixed_and_missing_reason", mixed_missing_candidates)
    _pick("cold_start_new_user", cold_candidates)
    _pick("active_diverse_aspects", diverse_candidates)

    if not chosen:
        first_uid = sorted(explanations_by_user)[0]
        chosen.append(("default", first_uid))
    return chosen


def _stream_explanations(
    explanations_dir: Path, k: int
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[tuple[str, str], dict[str, Any]],
    dict[str, Any],
    dict[str, Any] | None,
]:
    summary = json.loads((explanations_dir / "summary.json").read_text(encoding="utf-8"))
    source_summary_path = explanations_dir / "source_summary.json"
    if source_summary_path.is_file() and "verifier" in summary:
        exp_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
        verification_summary: dict[str, Any] | None = summary
    else:
        exp_summary = summary
        verification_summary = None
    templates: dict[tuple[str, str], dict[str, Any]] = {}
    with (explanations_dir / "claims.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            templates[(row["item_id"], row["aspect"])] = row

    by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with (explanations_dir / "recommendations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["rank"]) <= k:
                by_user[row["user_id"]].append(row)
    for rows in by_user.values():
        rows.sort(key=lambda r: int(r["rank"]))
    return by_user, templates, exp_summary, verification_summary


def _stream_baseline_top_k(path: Path, k: int) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            result[row["user_id"]] = list(row["ranked_item_ids"][:k])
    return result


def _stream_rankings_for_users(
    ranking_paths: Mapping[str, Path], user_ids: set[str], k: int
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, str]]:
    rankings: dict[str, dict[str, list[dict[str, Any]]]] = {m: {} for m in ranking_paths}
    hashes: dict[str, str] = {}
    for model_id, path in ranking_paths.items():
        manifest_path = path.with_suffix(".manifest.json")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            hashes[model_id] = str(
                manifest.get("configuration_hash")
                or manifest.get("output_sha256")
                or _sha256_file(path)
            )
        else:
            hashes[model_id] = _sha256_file(path)
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                uid = row["user_id"]
                if uid in user_ids:
                    rankings[model_id][uid] = [
                        {
                            "item_id": item_id,
                            "rank": idx,
                            "score": float(row["scores"][idx - 1]),
                            "fallback_reason": row.get("fallback_reason"),
                        }
                        for idx, item_id in enumerate(row["ranked_item_ids"][:k], start=1)
                    ]
                    if len(rankings[model_id]) == len(user_ids):
                        break
    return rankings, hashes


def _export_human_check_csv(
    output_path: Path,
    templates: Mapping[tuple[str, str], dict[str, Any]],
    titles: Mapping[str, str],
    seed: int = 7,
    per_stratum: int = 10,
) -> dict[str, Any]:
    by_direction: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key in sorted(templates):
        tpl = templates[key]
        if tpl.get("status") == "supported" and tpl.get("cited_evidence"):
            direction = str(tpl.get("sentiment_direction", ""))
            if direction in {"positive", "conflicting", "negative"}:
                by_direction[direction].append(tpl)

    rng = random.Random(seed)
    sampled: list[tuple[str, dict[str, Any]]] = []
    counts: dict[str, int] = {}
    for direction in ("positive", "conflicting", "negative"):
        pool = by_direction[direction]
        take = min(per_stratum, len(pool))
        counts[direction] = take
        chosen = rng.sample(pool, take) if take < len(pool) else list(pool)
        for tpl in chosen:
            sampled.append((direction, tpl))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "stratum",
        "item_id",
        "title",
        "aspect",
        "sentiment_direction",
        "positive_share",
        "support",
        "distinct_author_count",
        "display_verified",
        "passage_1_text",
        "passage_2_text",
        "passage_3_text",
        "human_aspect_ok",
        "human_polarity_ok",
        "human_about_product",
        "notes",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for stratum, tpl in sampled:
            passages = [p.get("text", "") for p in tpl.get("cited_evidence", [])[:3]]
            while len(passages) < 3:
                passages.append("")
            item_id = tpl["item_id"]
            writer.writerow(
                {
                    "stratum": stratum,
                    "item_id": item_id,
                    "title": titles.get(item_id, item_id),
                    "aspect": tpl["aspect"],
                    "sentiment_direction": tpl["sentiment_direction"],
                    "positive_share": tpl.get("positive_share"),
                    "support": round(float(tpl.get("support", 0.0)), 4),
                    "distinct_author_count": tpl.get("distinct_author_count", 0),
                    "display_verified": bool(tpl.get("display_verified", False)),
                    "passage_1_text": passages[0],
                    "passage_2_text": passages[1],
                    "passage_3_text": passages[2],
                    "human_aspect_ok": "",
                    "human_polarity_ok": "",
                    "human_about_product": "",
                    "notes": "",
                }
            )
    return {"path": str(output_path), "counts": counts, "total": len(sampled)}


def build_demo_bundle(
    snapshot_manifest_path: Path,
    *,
    evidence_path: Path,
    explanations_dir: Path,
    ranking_paths: Mapping[str, Path],
    evaluation_metrics_path: Path,
    output_path: Path,
    manifest_path: Path | None = None,
    cutoff_name: str = "t1",
    baseline_model_id: str = "b5_recent_popularity",
    default_model_id: str = "h0_fixed_hybrid",
    h0_aspect_weight: float = 0.2,
    k: int = 10,
    positive_threshold: float = 4.0,
    export_human_check: Path | None = None,
    audit_json_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble and validate a real-data DemoBundle JSON and manifest."""

    manifest = _load_manifest(snapshot_manifest_path)
    snapshot_id = str(manifest["snapshot_id"])
    dataset_hash = str(manifest["dataset_hash"])
    cutoff_timestamp = str(manifest["cutoffs"][cutoff_name])
    cutoff_ms = timestamp_value(cutoff_timestamp)

    if baseline_model_id not in ranking_paths:
        raise ValueError(f"baseline model {baseline_model_id!r} missing from --ranking inputs")
    if default_model_id not in ranking_paths:
        raise ValueError(f"default model {default_model_id!r} missing from --ranking inputs")

    explanations_by_user, templates, exp_summary, verification_summary = _stream_explanations(
        explanations_dir, k
    )
    baseline_top_k = _stream_baseline_top_k(ranking_paths[baseline_model_id], k)
    showcase = _select_showcase_users(explanations_by_user, baseline_top_k, k)
    selected_user_ids = {uid for _, uid in showcase}

    rankings_by_model, model_hashes = _stream_rankings_for_users(
        ranking_paths, selected_user_ids, k
    )

    selected_items: set[str] = set()
    for model_users in rankings_by_model.values():
        for rows in model_users.values():
            for row in rows:
                selected_items.add(row["item_id"])

    interaction_name = INTERACTIONS_BY_CUTOFF[cutoff_name]
    interaction_path = _resolve_artifact(snapshot_manifest_path, manifest, interaction_name)
    _verified_hash(manifest, interaction_name, interaction_path)
    interactions_tbl = pq.read_table(
        interaction_path, columns=["review_id", "user_id", "item_id", "rating", "timestamp"]
    )

    user_history: dict[str, list[str]] = defaultdict(list)
    user_pos_counts: Counter[str] = Counter()
    item_pos_users: dict[str, set[str]] = defaultdict(set)
    cited_review_ids: set[str] = set()

    for uid in selected_user_ids:
        for row in explanations_by_user.get(uid, []):
            for claim in row.get("claims", []):
                tpl = templates.get((row["item_id"], claim["aspect"]))
                if tpl:
                    for passage in tpl.get("cited_evidence", []):
                        cited_review_ids.add(passage["review_id"])

    review_timestamps: dict[str, str] = {}
    uid_col = interactions_tbl["user_id"].to_pylist()
    iid_col = interactions_tbl["item_id"].to_pylist()
    rat_col = interactions_tbl["rating"].to_pylist()
    rid_col = interactions_tbl["review_id"].to_pylist()
    ts_col = interactions_tbl["timestamp"].to_pylist()

    for rid, uid, iid, rating, ts in zip(rid_col, uid_col, iid_col, rat_col, ts_col, strict=True):
        if timestamp_value(ts) >= cutoff_ms:
            continue
        is_pos = rating is not None and float(rating) >= positive_threshold
        if is_pos:
            user_pos_counts[uid] += 1
            item_pos_users[iid].add(uid)
            if uid in selected_user_ids:
                user_history[uid].append(iid)
                selected_items.add(iid)
        if rid in cited_review_ids:
            review_timestamps[rid] = _iso_timestamp(ts)

    # Read metadata titles for selected items (and human check items if requested).
    metadata_path = _resolve_artifact(snapshot_manifest_path, manifest, "item_metadata")
    _verified_hash(manifest, "item_metadata", metadata_path)
    meta_tbl = pq.read_table(metadata_path, columns=["item_id", "title"])
    all_titles = dict(
        zip(meta_tbl["item_id"].to_pylist(), meta_tbl["title"].to_pylist(), strict=True)
    )

    # Stream evidence once for selected items, selected users, and global aspect priors.
    aspect_counts: Counter[str] = Counter()
    aspect_totals: dict[str, float] = defaultdict(float)
    aspect_weights: dict[str, float] = defaultdict(float)
    selected_item_evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    selected_user_evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with evidence_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            aspect = row.get("aspect")
            if aspect not in ASPECTS:
                continue
            if timestamp_value(row["timestamp"]) >= cutoff_ms:
                continue
            conf = float(row.get("confidence", 1.0))
            s_score = float(row.get("sentiment_score", 0.0))
            aspect_counts[aspect] += 1
            aspect_totals[aspect] += conf * s_score
            aspect_weights[aspect] += conf
            if row["item_id"] in selected_items:
                selected_item_evidence[row["item_id"]].append(row)
            author = row.get("author_id", row.get("user_id"))
            if author in selected_user_ids:
                selected_user_evidence[author].append(row)

    total_mentions = sum(aspect_counts.values())
    prior_dist = {
        aspect: (aspect_counts[aspect] / total_mentions if total_mentions else 1.0 / len(ASPECTS))
        for aspect in ASPECTS
    }
    prior_scores = {
        aspect: (aspect_totals[aspect] / aspect_weights[aspect] if aspect_weights[aspect] else 0.0)
        for aspect in ASPECTS
    }

    # Build users payload.
    users_payload: list[dict[str, Any]] = []
    for _, uid in showcase:
        history_unique = list(dict.fromkeys(user_history.get(uid, [])))
        learned = build_user_aspect_weights(
            selected_user_evidence.get(uid, []),
            user_id=uid,
            aspects=ASPECTS,
            prior_distribution=prior_dist,
            cutoff_timestamp=cutoff_timestamp,
        )
        users_payload.append(
            {
                "user_id": uid,
                "history_count": len(history_unique),
                "history_item_ids": history_unique,
                "learned_aspect_weights": learned,
            }
        )

    # Aggregate item profiles for selected items.
    profiles = aggregate_evidence(
        [row for iid in selected_items for row in selected_item_evidence.get(iid, ())],
        cutoff_timestamp=cutoff_timestamp,
        prior_scores=prior_scores,
        shrinkage_lambda=5.0,
        items=sorted(selected_items),
        aspects=ASPECTS,
    )

    items_payload: list[dict[str, Any]] = []
    bundle_evidence: list[dict[str, Any]] = []
    seen_evidence_keys: set[tuple[str, str, str]] = set()

    for iid in sorted(selected_items):
        scores_01: dict[str, float] = {}
        deviations: list[tuple[float, str]] = []
        for aspect in ASPECTS:
            prof = profiles[(iid, aspect)]
            scores_01[aspect] = max(0.0, min(1.0, (prof.score + 1.0) / 2.0))
            deviations.append((abs(prof.score - prof.prior_score), aspect))
        deviations.sort(key=lambda pair: (-pair[0], pair[1]))
        key_aspects = [aspect for _, aspect in deviations[:2]]
        title = str(all_titles.get(iid) or iid).strip() or iid
        items_payload.append(
            {
                "item_id": iid,
                "title": title,
                "key_aspects": key_aspects,
                "aspect_scores": scores_01,
            }
        )

    # Build rankings, claims, evidence, and graph paths.
    rankings_payload: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for model_id, user_map in rankings_by_model.items():
        model_dict: dict[str, list[dict[str, Any]]] = {}
        for _, uid in showcase:
            rows = user_map.get(uid, [])
            if model_id == default_model_id:
                exp_map = {row["item_id"]: row for row in explanations_by_user.get(uid, [])}
                formatted: list[dict[str, Any]] = []
                for r in rows:
                    iid = r["item_id"]
                    exp_row = exp_map.get(iid, {})
                    aspect_in_score = bool(exp_row.get("aspect_in_score", False))
                    parts = exp_row.get("score_parts") or {"score": r["score"]}
                    claim_list = exp_row.get("claims") or []
                    claim_aspect = claim_list[0]["aspect"] if claim_list else None
                    tpl = templates.get((iid, claim_aspect)) if claim_aspect else None
                    formatted.append(
                        {
                            "item_id": iid,
                            "rank": r["rank"],
                            "total_score": r["score"],
                            "component_scores": parts,
                            "aspect_weight": h0_aspect_weight if aspect_in_score else 0.0,
                            "support": float(tpl["support"]) if tpl else 0.0,
                            "aspect_in_score": aspect_in_score,
                            "dominant_score_part": exp_row.get("dominant_score_part"),
                            "fallback_reason": r.get("fallback_reason"),
                        }
                    )
                model_dict[uid] = formatted
            else:
                model_dict[uid] = [
                    {
                        "item_id": r["item_id"],
                        "rank": r["rank"],
                        "total_score": r["score"],
                        "component_scores": {model_id: r["score"]},
                        "aspect_weight": 0.0,
                        "support": 0.0,
                        "aspect_in_score": False,
                        "fallback_reason": r.get("fallback_reason"),
                    }
                    for r in rows
                ]
        rankings_payload[model_id] = model_dict

    # Build claims and cited evidence + review texts lookup.
    texts_path = _resolve_artifact(snapshot_manifest_path, manifest, "review_texts")
    _verified_hash(manifest, "review_texts", texts_path)
    if cited_review_ids:
        txt_tbl = pq.read_table(texts_path, columns=["review_id", "text"])
        txt_tbl = txt_tbl.filter(
            pc.is_in(txt_tbl["review_id"], value_set=pa.array(sorted(cited_review_ids)))
        )
        full_texts = dict(
            zip(txt_tbl["review_id"].to_pylist(), txt_tbl["text"].to_pylist(), strict=True)
        )
    else:
        full_texts = {}

    claims_payload: dict[str, dict[str, dict[str, Any]]] = {}
    graph_paths_payload: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for _, uid in showcase:
        user_claims: dict[str, dict[str, Any]] = {}
        user_paths: dict[str, list[dict[str, Any]]] = {}
        hist_items = list(dict.fromkeys(user_history.get(uid, [])))
        for row in explanations_by_user.get(uid, []):
            iid = row["item_id"]
            if row.get("claims"):
                c = row["claims"][0]
                aspect = c["aspect"]
                tpl = templates.get((iid, aspect), {})
                direction = str(c["sentiment_direction"])
                side = (
                    direction
                    if direction in ("positive", "negative")
                    else (
                        "negative"
                        if sum(
                            1
                            for p in tpl.get("cited_evidence", [])
                            if p.get("sentiment") == "negative"
                        )
                        > sum(
                            1
                            for p in tpl.get("cited_evidence", [])
                            if p.get("sentiment") == "positive"
                        )
                        else "positive"
                    )
                )
                cited_out: list[dict[str, Any]] = []
                for p in tpl.get("cited_evidence", []):
                    rid = p["review_id"]
                    text = p.get("text") or ""
                    if (
                        rid in full_texts
                        and isinstance(p.get("start"), int)
                        and isinstance(p.get("end"), int)
                    ):
                        slice_text = (full_texts[rid] or "")[p["start"] : p["end"]]
                        if slice_text:
                            text = slice_text
                    ts_iso = review_timestamps.get(rid, cutoff_timestamp)
                    role = "supporting" if p.get("sentiment") == side else "opposing"
                    ev_obj = {
                        "item_id": iid,
                        "aspect": aspect,
                        "review_id": rid,
                        "sentiment": p["sentiment"],
                        "support": float(tpl.get("support", 0.0)),
                        "text": text,
                        "timestamp": ts_iso,
                        "start": p.get("start"),
                        "end": p.get("end"),
                        "role": role,
                        "verified": bool(tpl.get("display_verified", False)),
                    }
                    cited_out.append(ev_obj)
                    ev_key = (iid, aspect, rid)
                    if ev_key not in seen_evidence_keys:
                        seen_evidence_keys.add(ev_key)
                        bundle_evidence.append(ev_obj)
                user_claims[iid] = {
                    "item_id": iid,
                    "aspect": aspect,
                    "status": c["status"],
                    "sentiment_direction": direction,
                    "positive_share": c.get("positive_share"),
                    "support": float(tpl.get("support", 0.0)),
                    "distinct_author_count": int(tpl.get("distinct_author_count", 0)),
                    "score_contribution": float(c.get("score_contribution", 0.0)),
                    "aspect_in_score": bool(row.get("aspect_in_score", False)),
                    "dominant_score_part": row.get("dominant_score_part"),
                    "refusal_reason": c.get("refusal_reason"),
                    "display_verified": bool(tpl.get("display_verified", False)),
                    "cited_evidence": cited_out,
                }
            # Compute 3-hop graph paths for warm users.
            if hist_items:
                item_users = item_pos_users.get(iid, set())
                paths: list[dict[str, Any]] = []
                for h_id in hist_items:
                    h_users = item_pos_users.get(h_id, set())
                    deg_h = len(h_users)
                    if deg_h == 0:
                        continue
                    shared = (h_users & item_users) - {uid}
                    if not shared:
                        continue
                    weight = sum(1.0 / (deg_h * user_pos_counts[v]) for v in shared)
                    if weight > 0.0:
                        paths.append(
                            {
                                "user_id": uid,
                                "item_id": iid,
                                "history_item_id": h_id,
                                "history_item_title": str(all_titles.get(h_id) or h_id),
                                "shared_reviewers": len(shared),
                                "weight": weight,
                            }
                        )
                paths.sort(
                    key=lambda p: (-p["weight"], -p["shared_reviewers"], p["history_item_id"])
                )
                if paths:
                    user_paths[iid] = paths[:5]
        claims_payload[uid] = user_claims
        if user_paths:
            graph_paths_payload[uid] = user_paths

    # Build metrics & evaluation summary.
    eval_metrics = json.loads(evaluation_metrics_path.read_text(encoding="utf-8"))
    metrics_rows: list[dict[str, Any]] = []
    for model_id, payload in eval_metrics.get("models", {}).items():
        if model_id not in rankings_payload:
            continue
        for metric_name in ("ndcg@5", "ndcg@10", "ndcg@20", "recall@5", "recall@10", "recall@20"):
            if metric_name in payload.get("metrics", {}):
                metrics_rows.append(
                    {
                        "metric": metric_name,
                        "value": float(payload["metrics"][metric_name]),
                        "split_role": f"recommendation_{cutoff_name}_test",
                        "run_id": str(eval_metrics.get("run_id", "evaluation")),
                        "model_id": model_id,
                        "model_hash": model_hashes.get(model_id, "unavailable"),
                    }
                )

    exp_metrics = exp_summary.get("metrics", {})
    faith = exp_metrics.get("faithfulness", {}).get("counts", {}).get("all", {})
    evaluation_summary = {
        "explanations": {
            "recommendations": int(exp_metrics.get("recommendations", 0)),
            "users": int(exp_metrics.get("users", 0)),
            "supported_share": float(exp_metrics.get("status_share", {}).get("supported", 0.0)),
            "status_by_history_slice": exp_metrics.get("status_by_history_slice", {}),
            "status_by_item_popularity": exp_metrics.get("status_by_item_popularity", {}),
            "status_by_item_age": exp_metrics.get("status_by_item_age", {}),
            "faithfulness": faith,
        },
        "accuracy": {
            "snapshot_id": eval_metrics.get("snapshot_id", snapshot_id),
            "eligible_users": int(eval_metrics.get("evaluation", {}).get("eligible_users", 0)),
            "reference_model": eval_metrics.get("bootstrap", {}).get("reference_model"),
            "bootstrap_samples": int(eval_metrics.get("bootstrap", {}).get("samples", 2000)),
            "models": {
                mid: {
                    "metrics": payload.get("metrics", {}),
                    "bootstrap": payload.get("bootstrap", {}),
                    "slices": payload.get("slices", {}),
                }
                for mid, payload in eval_metrics.get("models", {}).items()
            },
        },
    }
    if verification_summary is not None:
        verifier = verification_summary.get("verifier", {})
        evaluation_summary["verification"] = {
            "model_id": verifier.get("model_id"),
            "prompt_version": verifier.get("prompt_version"),
            "temperature": verifier.get("temperature"),
            "displayed_claims": int(verification_summary.get("displayed_claims", 0)),
            "displayed_claims_kept": int(verification_summary.get("displayed_claims_kept", 0)),
            "views": int(verification_summary.get("views", 0)),
            "views_kept": int(verification_summary.get("views_kept", 0)),
            "recommendation_status_share": verification_summary.get(
                "recommendation_status_share", {}
            ),
            "kept_by_direction": verification_summary.get("kept_by_direction", {}),
        }
    if audit_json_path is not None:
        audit_payload = json.loads(audit_json_path.read_text(encoding="utf-8"))
        judge_meta = audit_payload.get("judge", {})
        evaluation_summary["audit"] = {
            "result_kind": audit_payload.get("result_kind"),
            "judge": {
                key: judge_meta.get(key)
                for key in ("model_id", "model_revision", "prompt_version", "temperature", "seed")
                if key in judge_meta
            },
            "sample": audit_payload.get("sample", {}),
            "traceability": audit_payload.get("traceability", {}),
            "summary": audit_payload.get("summary", {}),
        }

    bundle_payload = {
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "dataset_hash": dataset_hash,
        "cutoff_timestamp": cutoff_timestamp,
        "configuration_hash": str(exp_summary.get("configuration_hash", "demo-v1")),
        "synthetic": False,
        "baseline_model_id": baseline_model_id,
        "default_model_id": default_model_id,
        "model_hashes": model_hashes,
        "users": users_payload,
        "items": items_payload,
        "rankings": rankings_payload,
        "evidence": bundle_evidence,
        "metrics": metrics_rows,
        "claims": claims_payload,
        "graph_paths": graph_paths_payload,
        "evaluation_summary": evaluation_summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(bundle_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Validate using the production service loader before writing manifest.
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from app.demo import load_demo_bundle

    load_demo_bundle(output_path)

    human_check_summary = None
    if export_human_check is not None:
        human_check_summary = _export_human_check_csv(export_human_check, templates, all_titles)

    resolved_manifest_path = manifest_path or output_path.with_suffix(".manifest.json")
    source_hashes = {
        "snapshot_manifest": _sha256_file(snapshot_manifest_path),
        "evidence": _sha256_file(evidence_path),
        "explanations_summary": _sha256_file(explanations_dir / "summary.json"),
        "evaluation_metrics": _sha256_file(evaluation_metrics_path),
    }
    source_summary_file = explanations_dir / "source_summary.json"
    if source_summary_file.is_file():
        source_hashes["explanations_source_summary"] = _sha256_file(source_summary_file)
    if audit_json_path is not None:
        source_hashes["audit_json"] = _sha256_file(audit_json_path)
    manifest_payload = {
        "schema_version": 1,
        "task": "T7.5",
        "run_id": f"t7-5-demo-{snapshot_id}",
        "status": "complete",
        "snapshot_id": snapshot_id,
        "dataset_hash": dataset_hash,
        "cutoff_timestamp": cutoff_timestamp,
        "configuration_hash": stable_model_hash(
            {
                "baseline_model_id": baseline_model_id,
                "default_model_id": default_model_id,
                "k": k,
                "showcase_roles": [role for role, _ in showcase],
            }
        ),
        "model_hashes": model_hashes,
        "bundle_path": str(output_path),
        "bundle_sha256": _sha256_file(output_path),
        "synthetic": False,
        "showcase_users": [{"role": role, "user_id": uid} for role, uid in showcase],
        "source_artifact_sha256": source_hashes,
        "human_check_export": human_check_summary,
    }
    resolved_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_manifest_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-manifest", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--explanations-dir", type=Path, required=True)
    parser.add_argument("--ranking", action="append", type=_parse_model_assignment, required=True)
    parser.add_argument("--evaluation-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cutoff", choices=("t0", "t1"), default="t1")
    parser.add_argument("--baseline-model", default="b5_recent_popularity")
    parser.add_argument("--default-model", default="h0_fixed_hybrid")
    parser.add_argument("--h0-aspect-weight", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--export-human-check", type=Path)
    parser.add_argument("--audit-json", type=Path)
    args = parser.parse_args()
    ranking_paths = dict(args.ranking)
    result = build_demo_bundle(
        args.snapshot_manifest,
        evidence_path=args.evidence,
        explanations_dir=args.explanations_dir,
        ranking_paths=ranking_paths,
        evaluation_metrics_path=args.evaluation_metrics,
        output_path=args.output,
        manifest_path=args.manifest,
        cutoff_name=args.cutoff,
        baseline_model_id=args.baseline_model,
        default_model_id=args.default_model,
        h0_aspect_weight=args.h0_aspect_weight,
        k=args.k,
        export_human_check=args.export_human_check,
        audit_json_path=args.audit_json,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "bundle_path": result["bundle_path"],
                "bundle_sha256": result["bundle_sha256"],
                "showcase_users": result["showcase_users"],
            }
        )
    )


if __name__ == "__main__":
    main()
