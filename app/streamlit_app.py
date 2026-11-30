"""Streamlit presenter view for the prepared TrustRec demo bundle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import streamlit as st
from app.demo import (
    DemoBundle,
    DemoLoadResult,
    DemoRecommendation,
    DemoValidationError,
    compare_rankings,
    evidence_for_item,
    load_demo_bundle_with_fallback,
    rank_recommendations,
)

MODEL_LABELS = {
    "b0_most_popular": "Baseline: most popular",
    "b3_ppr": "Baseline: Personalized PageRank",
    "b5_recent_popularity": "Baseline: recent popularity (30d)",
    "h0_fixed_hybrid": "TrustRec: H0 game hybrid (ADR-0022)",
    "t0_trustrec": "TrustRec: adaptive gate",
}

DIRECTION_LABELS = {
    "positive": "Positive",
    "negative": "Negative (trade-off)",
    "conflicting": "Mixed",
    "neutral": "Neutral",
}


@st.cache_resource(show_spinner=False)
def _load_bundle() -> DemoLoadResult:
    return load_demo_bundle_with_fallback()


def _model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


def _aspect_names(bundle: DemoBundle, user_id: str) -> tuple[str, ...]:
    aspects = set(bundle.users[user_id].learned_aspect_weights)
    for item in bundle.items.values():
        aspects.update(item.aspect_scores)
    return tuple(sorted(aspects))


def _score_text(score_parts: Mapping[str, float]) -> str:
    return ", ".join(f"{name} {value:.3f}" for name, value in sorted(score_parts.items()))


def _ranking_rows(
    recommendations: Sequence[DemoRecommendation],
    changed_items: set[str],
    baseline_ranks: Mapping[str, int] | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for recommendation in recommendations:
        claim = recommendation.claim
        direction = "-"
        if claim is not None and claim.status == "supported":
            label = DIRECTION_LABELS.get(claim.sentiment_direction, claim.sentiment_direction)
            if claim.positive_share is not None:
                direction = f"{label} ({claim.positive_share:.0%} pos)"
            else:
                direction = label
        elif claim is not None and claim.refusal_reason:
            direction = f"Abstained ({claim.refusal_reason})"
        moved = "Yes" if recommendation.item_id in changed_items else "No"
        if baseline_ranks is not None:
            base_rank = baseline_ranks.get(recommendation.item_id)
            if base_rank is None:
                moved = "New in top-K"
            elif base_rank != recommendation.rank:
                delta = base_rank - recommendation.rank
                sign = "+" if delta > 0 else ""
                moved = f"Yes ({sign}{delta} vs baseline)"
        rows.append(
            {
                "Rank": recommendation.rank,
                "Item": recommendation.title,
                "Item ID": recommendation.item_id,
                "Score": round(recommendation.total_score, 4),
                "Score parts": _score_text(recommendation.score_parts),
                "Evidence": recommendation.evidence_state,
                "Claim / Reason": direction,
                "Moved": moved,
            }
        )
    return rows


def _weight_rows(
    learned: Mapping[str, float], priorities: Mapping[str, float]
) -> list[dict[str, object]]:
    aspects = sorted(set(learned) | set(priorities))
    return [
        {
            "Aspect": aspect,
            "Learned weight": round(learned.get(aspect, 0.0), 4),
            "Temporary priority": round(priorities.get(aspect, 0.0), 4),
        }
        for aspect in aspects
    ]


def _metric_rows(bundle: DemoBundle, model_id: str) -> list[dict[str, object]]:
    rows = [metric for metric in bundle.metrics if metric.model_id == model_id]
    if not rows:
        rows = list(bundle.metrics)
    return [
        {
            "Metric": metric.metric,
            "Value": round(metric.value, 4),
            "Split": metric.split_role,
            "Run ID": metric.run_id,
            "Model hash": metric.model_hash,
        }
        for metric in rows
    ]


def _escape_dot(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _render_graph_paths(recommendation: DemoRecommendation) -> None:
    paths = recommendation.graph_paths
    if not paths:
        return
    st.markdown("**PageRank graph paths (3-hop co-review evidence)**")
    user_label = _escape_dot(paths[0].user_id)
    target_label = _escape_dot(f"{recommendation.title}\n({recommendation.item_id})")
    lines = [
        "digraph G {",
        '  rankdir="LR";',
        '  node [shape="box", style="rounded,filled", fontsize="10"];',
        f'  user [label="User\\n{user_label}", fillcolor="#E8F0FE"];',
        f'  target [label="{target_label}", fillcolor="#E6F4EA"];',
    ]
    for index, path in enumerate(paths):
        hist_node = f"h{index}"
        hist_label = _escape_dot(f"{path.history_item_title[:36]}\n({path.history_item_id})")
        lines.append(f'  {hist_node} [label="{hist_label}", fillcolor="#FEF7E0"];')
        lines.append(f'  user -> {hist_node} [label="rated >= 4"];')
        lines.append(
            f'  {hist_node} -> target [label="{path.shared_reviewers} co-reviewers\\n'
            f'w={path.weight:.4f}"];'
        )
    lines.append("}")
    st.graphviz_chart("\n".join(lines))
    st.table(
        [
            {
                "Past positive game": path.history_item_title,
                "Past item ID": path.history_item_id,
                "Shared positive co-reviewers": path.shared_reviewers,
                "2-step walk weight": round(path.weight, 6),
            }
            for path in paths
        ]
    )


def _render_evidence(bundle: DemoBundle, recommendations: Sequence[DemoRecommendation]) -> None:
    st.subheader("Source evidence")
    for recommendation in recommendations:
        claim = recommendation.claim
        header = f"{recommendation.rank}. {recommendation.title} ({recommendation.item_id})"
        with st.expander(header):
            st.write(f"Support state: `{recommendation.evidence_state}`")
            if recommendation.personalized_by_priorities:
                st.info(
                    "Interactive temporary priorities are active on this cold-start view; "
                    "stored learned weights remain unchanged."
                )
            elif not recommendation.aspect_in_score:
                st.caption(
                    "General game description (ADR-0010): aspect evidence is not part of the "
                    "ranking score for this cold-start recommendation."
                )
            if claim is not None:
                direction_text = DIRECTION_LABELS.get(
                    claim.sentiment_direction, claim.sentiment_direction
                )
                share_text = (
                    f" · Positive share: {claim.positive_share:.1%}"
                    if claim.positive_share is not None
                    else ""
                )
                verification_text = (
                    "ADR-0020 LLM-verified display passages"
                    if claim.display_verified
                    else "Unverified candidate passages (ADR-0020 LLM cache external)"
                )
                st.write(
                    f"Claim aspect: `{claim.aspect}` · Direction: **{direction_text}**"
                    f"{share_text} · Support: `{claim.support:.3f}` · "
                    f"Distinct authors: `{claim.distinct_author_count}`"
                )
                if recommendation.dominant_score_part:
                    st.caption(
                        f"Dominant score part: `{recommendation.dominant_score_part}` · "
                        f"Aspect score contribution: `{claim.score_contribution:.4f}` · "
                        f"{verification_text}"
                    )
                if claim.status != "supported":
                    st.warning(
                        f"Abstained (`{claim.status}`): "
                        f"{claim.refusal_reason or 'insufficient evidence'}"
                    )
                rows = claim.cited_evidence
            else:
                rows = evidence_for_item(bundle, recommendation.item_id)

            if not rows:
                st.info("No display passages are available for this item.")
            else:
                for row in rows:
                    role_prefix = f"[{row.role.upper()}] " if row.role else ""
                    st.markdown(f"**{role_prefix}{row.aspect} · {row.sentiment}**")
                    st.write(row.text)
                    st.caption(
                        f"Review ID: {row.review_id} · Source timestamp: {row.timestamp} · "
                        f"Support: {row.support:.2f}"
                    )
            _render_graph_paths(recommendation)


def _render_lineage(bundle: DemoBundle, model_id: str) -> None:
    with st.expander("Lineage and prepared metric"):
        st.table(
            [
                {"Field": "Snapshot ID", "Value": bundle.snapshot_id},
                {"Field": "Dataset hash", "Value": bundle.dataset_hash},
                {"Field": "Cutoff timestamp", "Value": bundle.cutoff_timestamp},
                {"Field": "Configuration hash", "Value": bundle.configuration_hash},
                {
                    "Field": "Model hash",
                    "Value": bundle.model_hashes.get(model_id, "unavailable"),
                },
            ]
        )
        st.table(_metric_rows(bundle, model_id))


def _render_results_tab(bundle: DemoBundle) -> None:
    summary = bundle.evaluation_summary
    if not summary:
        st.info(
            "This bundle does not include full-dataset evaluation tables. "
            "Set TRUSTREC_DEMO_BUNDLE to artifacts/demo/games_t1_demo_bundle.json "
            "to inspect real Video Games results."
        )
        return

    st.subheader("Primary results: Explanation quality (ADR-0018 & ADR-0022)")
    exp: Mapping[str, Any] = summary.get("explanations", {})
    if exp:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Recommendations", f"{exp.get('recommendations', 0):,}")
        col2.metric("Supported claims", f"{exp.get('supported_share', 0.0):.1%}")
        faithful = exp.get("faithfulness", {})
        tested = faithful.get("tested", 0)
        faithful_rate = faithful.get("faithful", 0) / tested if tested else 0.0
        col3.metric("Faithfulness (aspect scored)", f"{faithful_rate:.1%}")
        leaves = faithful.get("leaves_top_k", 0) / tested if tested else 0.0
        random_leaves = faithful.get("random_leaves_top_k", 0) / tested if tested else 0.0
        col4.metric("Leaves top-10 (cited vs random)", f"{leaves:.1%} vs {random_leaves:.1%}")

        verification = summary.get("verification")
        audit = summary.get("audit")
        if not verification and not audit:
            st.caption(
                "Note: ADR-0020 passage verification and deepseek-v4-pro audit metrics in T8.1 "
                "used external DeepSeek API outputs (99.5% verified coverage; 92.3% judge support, "
                "LLM agreement rather than human ground truth)."
            )
        if isinstance(verification, Mapping) and verification:
            st.markdown("**Verified display passages (ADR-0020)**")
            v_col1, v_col2, v_col3, v_col4 = st.columns(4)
            v_share = float(
                verification.get("recommendation_status_share", {}).get("supported", 0.0)
            )
            d_kept = int(verification.get("displayed_claims_kept", 0))
            d_total = int(verification.get("displayed_claims", 0))
            views_kept = int(verification.get("views_kept", 0))
            views_total = int(verification.get("views", 0))
            v_col1.metric("Verified coverage", f"{v_share:.1%}")
            v_col2.metric("Claims kept", f"{d_kept:,} / {d_total:,}")
            v_col3.metric("Views kept", f"{views_kept:,} / {views_total:,}")
            v_col4.metric("Verifier model", str(verification.get("model_id", "unknown")))
            st.caption(
                f"Prompt: `{verification.get('prompt_version', 'unavailable')}` · "
                f"Temperature: `{verification.get('temperature', 0)}`"
            )

        if isinstance(audit, Mapping) and audit:
            st.markdown("**Independent LLM-judge audit (LLM agreement, not human ground truth)**")
            judge_info = audit.get("judge", {})
            trace = audit.get("traceability", {})
            st.caption(
                f"{audit.get('result_kind', 'LLM agreement, not human ground truth')} · "
                f"Judge: `{judge_info.get('model_id', 'unavailable')}` · "
                f"Prompt: `{judge_info.get('prompt_version', 'unavailable')}` · "
                f"Temperature: `{judge_info.get('temperature', 0)}` · "
                f"Seed: `{judge_info.get('seed', 7)}` · "
                f"Traceability: `{trace.get('traceable', 0)} / {trace.get('passages', 0)}`"
            )
            audit_summary = audit.get("summary", {})
            strata_labels = (
                ("all_direction_strata", "All direction strata"),
                ("stratum:positive", "Positive"),
                ("stratum:negative", "Negative"),
                ("stratum:conflicting", "Mixed"),
                ("stratum:top_exposure", "Top 30 by exposure"),
            )
            audit_rows = []
            for key_name, label in strata_labels:
                block = audit_summary.get(key_name)
                if not isinstance(block, Mapping):
                    continue
                audit_rows.append(
                    {
                        "Stratum": label,
                        "Claims": int(block.get("claims", 0)),
                        "Aspect correct": f"{float(block.get('aspect_correct') or 0.0):.1%}",
                        "About product": f"{float(block.get('about_product') or 0.0):.1%}",
                        "Polarity agrees": (
                            f"{float(block.get('polarity_agrees_with_label') or 0.0):.1%}"
                        ),
                        "Derived support": (
                            f"{float(block.get('claim_supported_derived') or 0.0):.1%}"
                        ),
                    }
                )
            if audit_rows:
                st.table(audit_rows)
            top_block = audit_summary.get("stratum:top_exposure", {})
            weighted_top = top_block.get("claim_supported_derived_weighted_by_recommendations")
            if weighted_top is not None:
                st.metric(
                    "Top-30 exposure-weighted derived support (LLM agreement)",
                    f"{float(weighted_top):.1%}",
                )
        for title, key in (
            ("Coverage by history slice", "status_by_history_slice"),
            ("Coverage by item popularity", "status_by_item_popularity"),
            ("Coverage by item age", "status_by_item_age"),
        ):
            table = exp.get(key)
            if isinstance(table, Mapping) and table:
                st.markdown(f"**{title}**")
                st.table(
                    [
                        {
                            "Group": group,
                            "Recommendations": int(vals.get("recommendations", 0)),
                            "Supported": f"{float(vals.get('supported', 0.0)):.1%}",
                            "Insufficient support": (
                                f"{float(vals.get('insufficient_support', 0.0)):.1%}"
                            ),
                        }
                        for group, vals in table.items()
                    ]
                )

    st.subheader("Accuracy guardrail: Game-only t1 evaluation (ADR-0022)")
    acc: Mapping[str, Any] = summary.get("accuracy", {})
    models: Mapping[str, Any] = acc.get("models", {})
    if models:
        st.caption(
            f"Snapshot `{acc.get('snapshot_id', bundle.snapshot_id)}` · "
            f"Eligible users: `{acc.get('eligible_users', 0):,}` · "
            f"Reference: `{acc.get('reference_model', '')}` · "
            f"95% paired user bootstrap ({acc.get('bootstrap_samples', 2000)} samples)"
        )
        acc_rows = []
        for model_id, payload in models.items():
            metrics = payload.get("metrics", {})
            ndcg10_boot = payload.get("bootstrap", {}).get("ndcg@10", {})
            diff_text = "-"
            if "delta_estimate" in ndcg10_boot and ndcg10_boot.get("delta_estimate") is not None:
                diff_text = (
                    f"{ndcg10_boot['delta_estimate']:+.4f} "
                    f"[{ndcg10_boot['delta_lower']:+.4f}, {ndcg10_boot['delta_upper']:+.4f}]"
                )
            acc_rows.append(
                {
                    "Model": model_id,
                    "NDCG@5": round(float(metrics.get("ndcg@5", 0.0)), 4),
                    "NDCG@10": round(float(metrics.get("ndcg@10", 0.0)), 4),
                    "Diff NDCG@10 vs ref": diff_text,
                    "NDCG@20": round(float(metrics.get("ndcg@20", 0.0)), 4),
                    "Recall@5": round(float(metrics.get("recall@5", 0.0)), 4),
                    "Recall@10": round(float(metrics.get("recall@10", 0.0)), 4),
                    "Recall@20": round(float(metrics.get("recall@20", 0.0)), 4),
                }
            )
        st.table(acc_rows)

        slice_rows = []
        for model_id, payload in models.items():
            history_slices = payload.get("slices", {}).get("history", {})
            if not history_slices:
                continue
            slice_rows.append(
                {
                    "Model": model_id,
                    **{
                        slice_name: round(float(vals.get("ndcg@10", 0.0)), 4)
                        for slice_name, vals in history_slices.items()
                    },
                }
            )
        if slice_rows:
            st.markdown("**NDCG@10 by pre-cutoff history slice**")
            st.table(slice_rows)


def main() -> None:
    """Render the five-minute TrustRec presenter flow."""

    st.set_page_config(page_title="TrustRec demo", layout="wide")
    st.title("TrustRec evidence-aware recommendations")
    st.caption("Prepared snapshot demo with source evidence and temporary priorities")

    try:
        load_result = _load_bundle()
    except DemoValidationError as error:
        st.error(f"The demo bundle is unavailable: {error}")
        st.stop()

    bundle = load_result.bundle
    if load_result.used_fallback or bundle.synthetic:
        st.warning(
            "Using the synthetic fallback bundle. "
            f"The configured bundle could not load: {load_result.load_error}"
        )

    user_options = sorted(
        bundle.users,
        key=lambda user_id: (bundle.users[user_id].history_count, user_id),
    )
    with st.sidebar:
        st.header("Demo controls")
        st.selectbox("Snapshot", [bundle.snapshot_id], disabled=True)
        selected_user_id = st.selectbox(
            "User",
            user_options,
            format_func=lambda user_id: (
                f"{user_id} · {bundle.users[user_id].history_count} history events"
            ),
        )
        user = bundle.users[selected_user_id]
        model_options = [
            model_id
            for model_id in bundle.rankings
            if selected_user_id in bundle.rankings[model_id]
        ]
        default_model_idx = (
            model_options.index(bundle.default_model_id)
            if bundle.default_model_id in model_options
            else 0
        )
        selected_model_id = st.selectbox(
            "Model",
            model_options,
            index=default_model_idx,
            format_func=_model_label,
        )
        candidate_count = len(bundle.rankings[selected_model_id][selected_user_id])
        default_k = min(5, candidate_count) if candidate_count > 3 else min(3, candidate_count)
        k = st.slider(
            "K",
            min_value=1,
            max_value=min(10, candidate_count),
            value=default_k,
        )
        st.subheader("Temporary aspect priorities")
        priorities: dict[str, float] = {}
        for aspect in _aspect_names(bundle, selected_user_id):
            priority = st.slider(
                aspect.replace("_", " ").title(),
                min_value=0.0,
                max_value=2.0,
                value=0.0,
                step=0.1,
                key=f"priority-{aspect}",
            )
            if priority > 0.0:
                priorities[aspect] = priority

    baseline_model_id = (
        bundle.baseline_model_id
        if selected_user_id in bundle.rankings.get(bundle.baseline_model_id, {})
        else model_options[0]
    )
    try:
        baseline = rank_recommendations(
            bundle,
            user_id=selected_user_id,
            model_id=baseline_model_id,
            k=k,
        )
        default_selected = rank_recommendations(
            bundle,
            user_id=selected_user_id,
            model_id=selected_model_id,
            k=k,
        )
        selected = rank_recommendations(
            bundle,
            user_id=selected_user_id,
            model_id=selected_model_id,
            k=k,
            priorities=priorities,
        )
    except DemoValidationError as error:
        st.error(f"The selected prepared records are invalid: {error}")
        st.stop()

    rec_tab, results_tab = st.tabs(
        ["Recommendations & Evidence", "Measured Results (ADR-0018 & ADR-0022)"]
    )
    with rec_tab:
        model_changes = set(compare_rankings(baseline, default_selected))
        priority_changes = set(compare_rankings(default_selected, selected))
        baseline_ranks = {rec.item_id: rec.rank for rec in baseline}
        if user.history_count == 0 and not priorities:
            st.warning(
                f"Selected new user `{selected_user_id}` (0 pre-cutoff positive reviews). "
                "The ranking uses the recent-popularity fallback; aspect claims below are "
                "general game descriptions, not personal reasons."
            )
        elif user.history_count == 0 and priorities:
            st.info(
                f"Selected new user `{selected_user_id}` with interactive temporary priorities. "
                "Learned weights remain unchanged while temporary priorities re-rank the view."
            )
        else:
            st.info(
                f"Selected {selected_user_id} with {user.history_count} history events. "
                "The learned weights stay fixed while temporary priorities change the current view."
            )

        st.subheader("Learned preferences and temporary priorities")
        st.table(_weight_rows(user.learned_aspect_weights, priorities))

        first_column, second_column = st.columns(2)
        with first_column:
            st.subheader("Baseline ranking")
            st.caption(_model_label(baseline_model_id))
            st.table(_ranking_rows(baseline, model_changes))
        with second_column:
            st.subheader(_model_label(selected_model_id))
            st.table(
                _ranking_rows(
                    selected,
                    model_changes | priority_changes,
                    baseline_ranks=baseline_ranks,
                )
            )

        change_column, priority_column = st.columns(2)
        change_column.metric("Baseline to model rank changes", len(model_changes))
        priority_column.metric("Rank changes after priorities", len(priority_changes))
        _render_evidence(bundle, selected)
        _render_lineage(bundle, selected_model_id)

    with results_tab:
        _render_results_tab(bundle)


if __name__ == "__main__":
    main()
