from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


API_HOSTPORT = os.getenv("API_HOSTPORT")
API_BASE_URL = (
    f"http://{API_HOSTPORT}".rstrip("/")
    if API_HOSTPORT
    else os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
)

st.set_page_config(
    page_title="Responsible Credit AI",
    page_icon=":material/verified_user:",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.3rem;}
    div[data-testid="stMetric"] {
        background: transparent;
        border: 0;
        padding: 0;
        border-radius: 8px;
        color: #e2e8f0;
    }
    div[data-testid="stMetric"] * {
        color: #e2e8f0 !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #94a3b8 !important;
        font-weight: 650;
    }
    div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }
    h1, h2, h3 {letter-spacing: 0;}
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #314158 !important;
        background: rgba(15, 23, 43, 0.72);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str) -> dict[str, Any]:
    response = requests.get(f"{API_BASE_URL}{path}", timeout=60)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=90)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=300)
def load_metadata() -> dict[str, Any]:
    return api_get("/metadata")


@st.cache_data(ttl=300)
def load_metrics() -> dict[str, Any]:
    return api_get("/metrics")


@st.cache_data(ttl=300)
def load_governance_report() -> dict[str, Any]:
    return api_get("/governance/report")


@st.cache_data(ttl=60)
def load_monitoring_summary() -> dict[str, Any]:
    return api_get("/monitoring/summary")


@st.cache_data(ttl=60)
def load_prediction_logs() -> dict[str, Any]:
    return api_get("/logs/predictions?limit=100")


@st.cache_data(ttl=60)
def load_reviews() -> dict[str, Any]:
    return api_get("/reviews?limit=100")


def distribution_frame(distribution: dict[str, Any], label: str) -> pd.DataFrame:
    counts = distribution.get("counts", {})
    rates = distribution.get("rates", {})
    rows = [
        {"bucket": key, "count": counts.get(key, 0), "rate": rates.get(key, 0.0), "source": label}
        for key in sorted(set(counts) | set(rates))
    ]
    return pd.DataFrame(rows)


def compare_distribution(summary: dict[str, Any], metric: str) -> pd.DataFrame:
    logged = distribution_frame(summary["logged"].get(metric, {}), "Logged predictions")
    baseline = distribution_frame(summary["baseline"].get(metric, {}), "Validation baseline")
    return pd.concat([logged, baseline], ignore_index=True)


def applicant_form(metadata: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    schema = metadata["feature_schema"]
    values: dict[str, Any] = {}
    columns = st.columns(3)
    for index, (feature, spec) in enumerate(schema.items()):
        container = columns[index % 3]
        label = spec["label"]
        default = defaults.get(feature, spec.get("default"))
        if spec["type"] == "number":
            values[feature] = container.number_input(
                label,
                min_value=int(spec["min"]),
                max_value=int(spec["max"]),
                value=int(default),
                step=1,
            )
        else:
            options = {int(key): value for key, value in spec["options"].items()}
            values[feature] = container.selectbox(
                label,
                options=list(options.keys()),
                index=list(options.keys()).index(int(default)),
                format_func=lambda key, opts=options: f"{key}: {opts[key]}",
            )
    return values


def show_overview(metadata: dict[str, Any], metrics: dict[str, Any]) -> None:
    best = metrics["best_metrics"]
    dataset = metadata["dataset"]
    """# :material/verified_user: Responsible Credit AI
    Credit-risk prediction with explainability, fairness monitoring, and cited governance evidence.
    """

    top_cols = st.columns([1, 3])
    with top_cols[0].container(border=True, height="stretch", vertical_alignment="center"):
        st.caption("MODEL SNAPSHOT")
        st.metric("Selected model", metrics["model_name"].replace("_", " ").title())
        st.metric("ROC-AUC", f"{best['roc_auc']:.3f}")
        st.metric("Bad-credit rate", f"{dataset['bad_credit_rate']:.1%}")
        st.metric("Dataset rows", f"{dataset['rows']:,}")

    threshold_df = pd.DataFrame(metrics["threshold_table"])
    with top_cols[1].container(border=True, height="stretch", vertical_alignment="center"):
        st.subheader("Threshold Tradeoff")
        fig = px.line(
            threshold_df,
            x="threshold",
            y=["precision", "recall", "f1"],
            markers=True,
        )
        fig.update_layout(
            height=430,
            legend_title_text="Metric",
            margin=dict(l=16, r=16, t=16, b=16),
        )
        st.plotly_chart(fig, use_container_width=True)

    bottom_cols = st.columns([1, 1])
    with bottom_cols[0].container(border=True, height="stretch"):
        st.subheader("Decision Flow")
        st.write(
            "Applicant records are scored by the API, converted into approve/manual-review/decline bands, "
            "and paired with reason codes for review."
        )
    with bottom_cols[1].container(border=True, height="stretch"):
        st.subheader("Responsible AI Controls")
        st.write(
            "The model excludes sensitive review fields from training, reports fairness slices, and links "
            "model risk back to the data card, model card, and risk register."
        )


def show_predict(metadata: dict[str, Any]) -> None:
    st.title("Predict Applicant")
    sample_name = st.pills(
        "Scenario",
        options=list(metadata["sample_applicants"].keys()),
        default="manual_review",
    )
    applicant = applicant_form(metadata, metadata["sample_applicants"][sample_name])
    if st.button("Score Applicant", type="primary"):
        result = api_post("/predict", applicant)
        col1, col2, col3 = st.columns(3)
        col1.metric("Bad-credit probability", f"{result['probability_bad_credit']:.1%}")
        col2.metric("Risk band", result["risk_band"].replace("_", " ").title())
        col3.metric("Decision", result["decision"].replace("_", " ").title())
        st.subheader("Top Reason Codes")
        st.dataframe(pd.DataFrame(result["top_reason_codes"]), use_container_width=True)


def show_model_performance(metrics: dict[str, Any]) -> None:
    st.title("Model Performance")
    model_rows = []
    for model_name, values in metrics["model_results"].items():
        row = {"model": model_name.replace("_", " ").title()}
        row.update({key: values[key] for key in ["roc_auc", "balanced_accuracy", "precision", "recall", "f1"]})
        model_rows.append(row)
    model_df = pd.DataFrame(model_rows)
    st.dataframe(model_df, use_container_width=True)
    st.plotly_chart(
        px.bar(model_df, x="model", y="roc_auc", text_auto=".3f", title="Model Comparison by ROC-AUC"),
        use_container_width=True,
    )

    cm = metrics["best_metrics"]["confusion_matrix"]
    matrix = [[cm["true_good_pred_good"], cm["true_good_pred_bad"]], [cm["true_bad_pred_good"], cm["true_bad_pred_bad"]]]
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Predicted good", "Predicted bad"],
            y=["Actual good", "Actual bad"],
            colorscale="YlGnBu",
            text=matrix,
            texttemplate="%{text}",
        )
    )
    fig.update_layout(title="Confusion Matrix at 0.50 Classification Threshold")
    st.plotly_chart(fig, use_container_width=True)


def show_explainability(metadata: dict[str, Any], metrics: dict[str, Any]) -> None:
    st.title("Explainability & Fairness")
    applicant = applicant_form(metadata, metadata["sample_applicants"]["manual_review"])
    if st.button("Generate Explanation"):
        explanation = api_post("/explain", applicant)
        rows = pd.DataFrame(explanation["top_contributions"])
        st.caption(f"Explanation method: {explanation['method']}")
        st.plotly_chart(
            px.bar(rows, x="contribution", y="label", orientation="h", color="direction"),
            use_container_width=True,
        )
        st.dataframe(rows, use_container_width=True)

    st.subheader("Fairness Metrics")
    fairness = metrics["fairness"]["sensitive_features"]
    selected = st.selectbox("Sensitive feature", list(fairness.keys()))
    group_rows = pd.DataFrame(fairness[selected]["groups"]).T.reset_index(names="group")
    st.dataframe(group_rows, use_container_width=True)
    st.plotly_chart(
        px.bar(group_rows, x="group", y="selection_rate", title="Bad-credit Flag Rate by Group"),
        use_container_width=True,
    )


def show_governance() -> None:
    st.title("Governance Assistant")
    report = load_governance_report()
    col1, col2 = st.columns([1, 2])
    col1.metric("Governance docs", len(report["documents"]))
    col1.metric("Retrieval chunks", report["retrieval_chunks"])
    col1.metric("LLM mode", "Off" if not report["llm_enabled"] else "On")
    col2.json(report["framework_alignment"])

    question = st.text_input("Ask about model risk, data limits, fairness, or review controls")
    if st.button("Search Governance Docs", type="primary") and question:
        answer = api_post("/governance/ask", {"question": question, "top_k": 4})
        st.metric("Trust score", f"{answer['trust_score']:.0%}")
        st.metric("Hallucination risk", f"{answer['hallucination_risk']:.0%}")
        st.write(answer["answer"])
        st.subheader("Claim Checks")
        st.dataframe(pd.DataFrame(answer["claim_checks"]), use_container_width=True)
        st.subheader("Sources")
        st.dataframe(pd.DataFrame(answer["sources"]), use_container_width=True)


def show_monitoring() -> None:
    st.title("Monitoring & Drift")
    summary = load_monitoring_summary()
    logs = load_prediction_logs()
    reviews = load_reviews()

    if summary["empty_state"]:
        st.info("No live prediction logs yet. Score a few applicants to populate SQL-driven monitoring.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Logged predictions", summary["total_predictions"])
    avg_probability = summary["average_probability"]
    col2.metric("Avg bad-credit probability", "n/a" if avg_probability is None else f"{avg_probability:.1%}")
    col3.metric("Review notes", summary["review_note_count"])
    col4.metric("Baseline records", summary["baseline"].get("count", 0))

    chart_cols = st.columns(2)
    with chart_cols[0].container(border=True):
        st.subheader("Decision Mix")
        frame = compare_distribution(summary, "decision_mix")
        if not frame.empty:
            st.plotly_chart(
                px.bar(frame, x="bucket", y="rate", color="source", barmode="group", text_auto=".0%"),
                use_container_width=True,
            )
    with chart_cols[1].container(border=True):
        st.subheader("Risk Band Mix")
        frame = compare_distribution(summary, "risk_band_mix")
        if not frame.empty:
            st.plotly_chart(
                px.bar(frame, x="bucket", y="rate", color="source", barmode="group", text_auto=".0%"),
                use_container_width=True,
            )

    delta_rows = [
        {"decision": decision, "delta_vs_baseline": delta}
        for decision, delta in summary.get("decision_rate_delta_vs_baseline", {}).items()
    ]
    if delta_rows:
        with st.container(border=True):
            st.subheader("Decision Rate Delta vs Baseline")
            st.dataframe(pd.DataFrame(delta_rows), use_container_width=True)

    drift_cols = st.columns(3)
    for container, title, metric in [
        (drift_cols[0], "Probability Buckets", "probability_buckets"),
        (drift_cols[1], "Amount Buckets", "amount_buckets"),
        (drift_cols[2], "Duration Buckets", "duration_buckets"),
    ]:
        with container.container(border=True):
            st.subheader(title)
            frame = compare_distribution(summary, metric)
            if not frame.empty:
                st.plotly_chart(
                    px.bar(frame, x="bucket", y="rate", color="source", barmode="group"),
                    use_container_width=True,
                )

    fairness_cols = st.columns(2)
    for container, title, metric in [
        (fairness_cols[0], "Logged Age Group Mix", "age_group_mix"),
        (fairness_cols[1], "Logged Foreign Worker Group Mix", "foreign_worker_group_mix"),
    ]:
        with container.container(border=True):
            st.subheader(title)
            frame = distribution_frame(summary["logged"].get(metric, {}), "Logged predictions")
            if frame.empty:
                st.caption("No logged group data yet.")
            else:
                st.plotly_chart(px.bar(frame, x="bucket", y="count", text_auto=True), use_container_width=True)

    st.subheader("Recent Prediction Events")
    recent = pd.DataFrame(logs["predictions"])
    if recent.empty:
        st.caption("No prediction events have been logged yet.")
    else:
        st.dataframe(
            recent[
                [
                    "id",
                    "created_at",
                    "probability_bad_credit",
                    "decision",
                    "risk_band",
                    "age_group",
                    "foreign_worker_group",
                    "amount_bucket",
                    "duration_bucket",
                ]
            ],
            use_container_width=True,
        )

    with st.form("review-note"):
        st.subheader("Add Review Note")
        prediction_id = st.number_input("Prediction ID", min_value=1, step=1, value=1)
        status = st.selectbox("Status", ["manual_review", "approved_after_review", "declined_after_review", "needs_policy_check"])
        note = st.text_area("Note", placeholder="Example: Borderline score; verify income and debt-to-income policy.")
        submitted = st.form_submit_button("Save Review Note")
        if submitted and note.strip():
            api_post(
                "/reviews",
                {
                    "prediction_id": int(prediction_id),
                    "reviewer": "portfolio_reviewer",
                    "status": status,
                    "note": note.strip(),
                },
            )
            st.cache_data.clear()
            st.success("Review note saved.")

    review_rows = pd.DataFrame(reviews["reviews"])
    if not review_rows.empty:
        st.subheader("Review Notes")
        st.dataframe(review_rows, use_container_width=True)


def main() -> None:
    try:
        metadata = load_metadata()
        metrics = load_metrics()
    except Exception as exc:
        st.error(f"Could not connect to API at {API_BASE_URL}: {exc}")
        return

    page = st.sidebar.radio(
        "Page",
        [
            "Overview",
            "Predict Applicant",
            "Model Performance",
            "Explainability & Fairness",
            "Monitoring & Drift",
            "Governance Assistant",
        ],
    )

    if page == "Overview":
        show_overview(metadata, metrics)
    elif page == "Predict Applicant":
        show_predict(metadata)
    elif page == "Model Performance":
        show_model_performance(metrics)
    elif page == "Explainability & Fairness":
        show_explainability(metadata, metrics)
    elif page == "Monitoring & Drift":
        show_monitoring()
    else:
        show_governance()


if __name__ == "__main__":
    main()
