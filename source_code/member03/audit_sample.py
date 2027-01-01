"""Independent verification for the specific Team 13 balanced CSV and guide experiment."""

import json
from pathlib import Path
from math import isclose
import pandas as pd
from verify import verify, require

ROOT = Path(__file__).resolve().parents[2]
base = ROOT / "member03_runs/guide"
out = base / "results"


def load(folder):
    return pd.read_csv(
        next((base / folder).glob("part*.csv")),
        dtype={"user_id": str},
        float_precision="round_trip",
    )


def run():
    verify()
    source = pd.read_csv(
        ROOT / "dataset/events_balanced_48600.csv", dtype=str, keep_default_na=False
    )
    require(
        len(source) == 48600 and not source.duplicated().any(),
        "Unexpected sample size or duplicates",
    )
    raw = pd.read_csv(
        next((base / "data/01_ingested_raw_csv").glob("part*.csv")),
        dtype=str,
        keep_default_na=False,
    )
    from collections import Counter
    require(source.columns.equals(raw.columns), "Header mismatch")
    require(Counter(source.itertuples(index=False, name=None)) ==
            Counter(raw.itertuples(index=False, name=None)), "Raw data mismatch")
    d = source.copy()
    d["day"] = pd.to_datetime(
        d.event_time, format="%Y-%m-%d %H:%M:%S UTC", utc=True
    ).dt.normalize()
    d["price"] = pd.to_numeric(d.price)
    require((d.price > 0).all() and d.user_id.ne("").all(), "Unexpected invalid inputs")
    obs = d[d.day.between("2020-12-15", "2021-01-14")]
    buys = obs[obs.event_type == "purchase"].copy()
    buys["user_session"] = buys.user_session.replace("", "missing_session")
    follow = d[d.day.between("2021-01-15", "2021-02-13") & d.event_type.eq("purchase")]
    expected = buys.groupby("user_id").agg(
        purchase_sessions=("user_session", "nunique"),
        total_spend=("price", "sum"),
        last=("day", "max"),
    )
    expected["days_since_last_purchase"] = (
        pd.Timestamp("2021-01-15", tz="UTC") - expected.pop("last")
    ).dt.days
    expected["label"] = (~expected.index.isin(follow.user_id)).astype(int)
    counts = pd.crosstab(obs.user_id, obs.event_type)
    expected["total_views"] = counts["view"]
    expected["total_carts"] = counts["cart"]
    expected["unique_products_viewed"] = obs.groupby("user_id").product_id.nunique()
    actual = load("data/03_features_labelled_csv").set_index("user_id").sort_index()
    pd.testing.assert_frame_equal(
        expected[actual.columns], actual, check_dtype=False, atol=1e-8, rtol=0
    )
    pred = load("results/predictions_GBT_csv")
    require(
        ((pred.risk_score > 0.5) == pred.prediction).all(), "Score/decision mismatch"
    )
    m = json.loads((out / "metrics.json").read_text())
    metrics = m["metrics"]
    week = m["weeks"][0]
    matrix = pd.crosstab(pred.label, pred.prediction).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0
    )
    tn, fp, fn, tp = map(int, matrix.to_numpy().flatten())
    n = len(pred)
    require(
        [tn, fp, fn, tp] == [metrics[k] for k in ("tn", "fp", "fn", "tp")],
        "Matrix mismatch",
    )
    p, r, f = [], [], []
    for i in [0, 1]:
        hit = matrix.loc[i, i]
        p.append(hit / max(1, matrix[i].sum()))
        r.append(hit / matrix.loc[i].sum())
        f.append(2 * hit / (matrix[i].sum() + matrix.loc[i].sum()))
    for name, x in zip(["precision", "recall", "f1"], [p, r, f]):
        require(isclose(metrics[name], x[1]), name)
        require(
            isclose(
                metrics["weighted_" + name], ((tn + fp) * x[0] + (tp + fn) * x[1]) / n
            ),
            "weighted " + name,
        )
    # Spark integrates the precision-recall curve by trapezoids, grouping equal scores.
    g = (
        pred.groupby("raw_margin")
        .label.agg(["sum", "count"])
        .sort_index(ascending=False)
        .cumsum()
    )
    prec = g["sum"] / g["count"]
    recall = g["sum"] / (tp + fn)
    area = (
        (prec + prec.shift(fill_value=prec.iloc[0]))
        / 2
        * recall.diff().fillna(recall.iloc[0])
    ).sum()
    require(isclose(metrics["pr_auc"], area, abs_tol=1e-10), "PR area mismatch")
    k = max(1, n // 10)
    baseline = pred.sort_values(
        ["days_since_last_purchase", "user_id"], ascending=[False, True]
    ).head(k)
    require(
        isclose(baseline.label.mean(), week["recency_precision"]),
        "Recency baseline mismatch",
    )
    require(isclose(pred.label.mean(), week["inactivity_rate"]), "Prevalence mismatch")
    daily = pd.crosstab(d.day, d.event_type)
    summary = dict(
        eligible=len(expected),
        recorded_repeats=int(expected.label.eq(0).sum()),
        no_recorded_repeat=int(expected.label.eq(1).sum()),
        observation_events=len(obs),
        purchase_events=len(buys),
        distinct_users=d.user_id.nunique(),
        days=len(daily),
        days_matching_3_views_2_carts_1_purchase=int(
            (
                (daily["view"] == 3 * daily.purchase)
                & (daily.cart == 2 * daily.purchase)
            ).sum()
        ),
        test_buyers=n,
        correct=tn + tp,
        repeat_recall=r[0],
        balanced_accuracy=sum(r) / 2,
        always_inactive_accuracy=pred.label.mean(),
        shortlisted=k,
        unique_scores=pred.risk_score.nunique(),
        tied_at_shortlist_boundary=int(
            pred.risk_score.eq(pred.risk_score.nlargest(k).min()).sum()
        ),
    )
    text = json.dumps(summary, indent=2)
    (out / "audit.json").write_text(text, encoding="utf8")
    print(text)
    print("PASS | Independent audit complete")


if __name__ == "__main__":
    run()
