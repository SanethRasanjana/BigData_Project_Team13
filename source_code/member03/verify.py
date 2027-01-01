"""Independent check of the guide CSVs using only the Python standard library."""

import csv
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from collections import defaultdict

base = Path(__file__).resolve().parents[2] / "member03_runs/guide"


def rows(folder):
    files = list(folder.glob("part*.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one CSV in {folder}")
    with files[0].open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file, escapechar=chr(92))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify():
    data = base / "data"
    out = base / "results"
    buyers = defaultdict(
        lambda: dict(
            views=0,
            carts=0,
            products=set(),
            sessions=set(),
            total=Decimal(0),
            last=None,
        )
    )
    future = set()
    valid = 0
    for row in rows(data / "02_cleaned_validated_csv"):
        valid += 1
        d = row["event_date"]
        uid = row["user_id"]
        event = row["event_type"]
        if "2020-12-15" <= d < "2021-01-15":
            x = buyers[uid]
            x["views"] += int(event == "view")
            x["carts"] += int(event == "cart")
            if row["product_id"]:
                x["products"].add(row["product_id"])
            if event == "purchase":
                x["sessions"].add(row["user_session"])
                x["total"] += Decimal(row["price"])
                x["last"] = max(x["last"] or d, d)
        elif "2021-01-15" <= d < "2021-02-14" and event == "purchase":
            future.add(uid)
    rejected = sum(1 for _ in rows(data / "rejected_csv"))
    require(
        valid + rejected == sum(1 for _ in rows(data / "01_ingested_raw_csv")),
        "Row accounting failed",
    )
    eligible = {uid for uid, b in buyers.items() if b["last"]}
    combined = {}
    for name in ["04_train_80_csv", "04_test_20_csv"]:
        ids = set()
        for row in rows(data / name):
            uid = row["user_id"]
            require(
                uid in eligible and uid not in combined,
                "Duplicate or ineligible customer",
            )
            ids.add(uid)
            combined[uid] = row
            b = buyers[uid]
            expected = [
                b["views"],
                b["carts"],
                len(b["sessions"]),
                b["total"],
                len(b["products"]),
                (date(2021, 1, 15) - date.fromisoformat(b["last"])).days,
                int(uid not in future),
            ]
            actual = [
                Decimal(row[k])
                for k in [
                    "total_views",
                    "total_carts",
                    "purchase_sessions",
                    "total_spend",
                    "unique_products_viewed",
                    "days_since_last_purchase",
                    "label",
                ]
            ]
            require(expected == actual, "Feature or outcome mismatch")
    require(combined.keys() == eligible, "Missing customers")
    labels = list(rows(data / "03_features_labelled_csv"))
    require(
        len(labels) == len(eligible) and {r["user_id"]: r for r in labels} == combined,
        "Split mismatch",
    )
    scores = list(rows(out / "predictions_GBT_csv"))
    require(
        len(scores) == len(ids) and {s["user_id"] for s in scores} == ids,
        "Test IDs differ",
    )
    require(
        all(
            int(float(s["label"])) == int(combined[s["user_id"]]["label"])
            and 0 <= float(s["risk_score"]) <= 1
            for s in scores
        ),
        "Invalid prediction record",
    )
    metrics = json.loads((out / "metrics.json").read_text())
    k = max(1, len(scores) // 10)
    scores.sort(key=lambda s: (-float(s["risk_score"]), s["user_id"]))
    require(
        all(
            (s["shortlist"].lower() == "true") == (i < k) for i, s in enumerate(scores)
        ),
        "Ranking mismatch",
    )
    require(
        abs(
            sum(float(s["label"]) for s in scores[:k]) / k
            - metrics["weeks"][0]["top10_precision"]
        )
        < 1e-9,
        "Precision mismatch",
    )
    correct = sum(float(s["label"]) == float(s["prediction"]) for s in scores)
    require(
        abs(correct / len(scores) - metrics["metrics"]["accuracy"]) < 1e-9,
        "Accuracy mismatch",
    )
    print(
        f"PASS | {valid} accepted events | {len(eligible)} buyers | {len(scores)} predictions | {k} shortlisted"
    )


if __name__ == "__main__":
    verify()
