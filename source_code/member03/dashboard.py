"""Read compact evaluation results without starting a Spark session."""

import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Team 13 | Purchase inactivity", layout="wide")
base = Path(__file__).resolve().parents[2] / "member03_runs"
st.title("Who may skip their next purchase?")
st.caption(
    "Team 13  /  Member 03     •     Gradient-boosted trees     •     30-day follow-up"
)
available = [
    m for m in ("guide", "weekly") if (base / m / "results/metrics.json").exists()
]
if not available:
    st.info("Run all six steps to see the evaluation.")
    st.stop()
mode = st.sidebar.selectbox("Experiment", available)
out = base / mode / "results"
report = json.loads((out / "metrics.json").read_text())
training = json.loads((out / "training.json").read_text())
m = report["metrics"]
weeks = pd.DataFrame(report["weeks"]).set_index("cutoff")
st.subheader("Held-out results")
st.caption(
    f"Selected model • {report['model']}    |    Label 1 means no recorded repeat purchase."
)
for tile, key, label in zip(
    st.columns(4),
    ["mean_weekly_top10_precision", "pr_auc", "recall", "weighted_f1"],
    ["Top 10% precision", "PR-AUC", "Inactivity recall", "Weighted F1"],
):
    tile.metric(label, f"{m[key]:.1%}")
repeat = m["tn"] + m["fp"]
inactive = m["tp"] + m["fn"]
n = repeat + inactive
repeat_recall = m["tn"] / repeat
balanced = (repeat_recall + m["recall"]) / 2
for tile, label, value in zip(
    st.columns(4),
    [
        "GBT accuracy",
        "Always inactive accuracy",
        "Repeat-buyer recall",
        "Balanced accuracy",
    ],
    [m["accuracy"], inactive / n, repeat_recall, balanced],
):
    tile.metric(label, f"{value:.2%}")
if min(repeat, inactive) / n < 0.1:
    st.warning(
        f"Only {repeat:,} of {n:,} test observations show a repeat purchase. "
        f"The model identified {m['tn']:,} of these. Compare both classes before interpreting accuracy."
    )
st.bar_chart(
    weeks[["top10_precision", "recency_precision", "inactivity_rate"]], stack=False
)
st.caption(
    "Each bar compares the model shortlist, the longest purchase gaps and all held-out buyers."
)
a, b = st.columns(2)
a.subheader("Confusion matrix")
a.table(
    pd.DataFrame(
        [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
        columns=["Predict repeat", "Predict inactive"],
        index=["Actual repeat", "Actual inactive"],
    )
)
b.subheader("Feature importance")
b.bar_chart(
    pd.Series(training["models"][report["model"]]["importance"], name="Importance")
)
st.subheader("Review list")
week = st.selectbox("Cutoff in UTC", weeks.index)
df = pd.read_csv(
    next((out / "predictions_GBT_csv").glob("part*.csv")),
    dtype={"user_id": str},
    float_precision="round_trip",
)
# Replace identifiers before sending any table to the browser.
df["customer"] = [
    "Buyer %04d" % i for i in pd.factorize(df.pop("user_id"), sort=True)[0] + 1
]
subset = df[df.cutoff == week]
boundary = subset.loc[subset.shortlist, "risk_score"].min()
ties = subset.risk_score.eq(boundary)
places = int((ties & subset.shortlist).sum())
if ties.sum() > places:
    st.warning(
        f"{ties.sum()} buyers tied for {places} places at the cutoff. "
        "Ascending customer ID breaks ties. Shortlist precision can change with the tie rule."
    )
if st.checkbox("Show only the highest-risk 10%", True):
    subset = subset[subset.shortlist]
st.dataframe(
    subset[
        [
            "customer",
            "risk_score",
            "days_since_last_purchase",
            "purchase_sessions",
            "total_spend",
            "total_views",
            "total_carts",
            "prediction",
            "label",
        ]
    ],
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "Buyer numbers are local aliases. Scores rank customers and may be uncalibrated on a balanced sample."
)
