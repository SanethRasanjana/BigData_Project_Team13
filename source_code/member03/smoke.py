"""Local integration test. No real customer records or production outputs touched."""

import tempfile
import json
import csv
from pathlib import Path
from pipeline import CUT, DAY, session, prepare, read, clean, features


def fixture(path):
    with path.open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            "event_time event_type product_id category_id category_code brand price user_id user_session".split()
        )

        def row(i, offset, kind, price=10, session="s"):
            w.writerow(
                [
                    f"{CUT+offset*DAY} 00:00:00 UTC",
                    kind,
                    offset,
                    1,
                    "",
                    "",
                    price,
                    i,
                    session,
                ]
            )

        for offset in range(-31, 30):
            row("browser", offset, "view")
        for i in range(200):
            row(i, -1 - i % 28, "purchase")
            row(i, -2, "view", 500)
            if i % 2:
                row(i, 0, "purchase", 750)
                row(i, 1, "cart")
            else:
                row(i, 30, "purchase")
        row("invalid", -2, "purchase", -1)
        row("", -2, "purchase")
        row("000", -31, "purchase", 15, "")
        row("000", 29, "purchase")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "events.csv"
        fixture(src)
        spark = session()
        try:
            for step in range(1, 5):
                prepare(spark, root / "data", root / "results", src, True, step)
            rows = {
                r.user_id: r
                for r in read(spark, root / "data/03_features_labelled_csv").collect()
            }
            assert len(rows) == 201 and rows["000"].label == "0"
            assert (
                rows["000"].purchase_sessions == "1"
                and rows["000"].days_since_last_purchase == "31"
            )
            assert rows["0"].label == "1" and rows["1"].label == "0"
            assert float(rows["1"].total_spend) == 10 and rows["1"].total_carts == "0"
            assert rows["1"].unique_products_viewed == "1"
            assert json.loads((root / "results/quality.json").read_text())[
                "rejects"
            ] == {"missing user": 1, "invalid price": 1}
            strict = features(
                clean(read(spark, src)).filter("rejection is null"),
                CUT - 30 * DAY,
                CUT,
                False,
            )
            assert strict.count() == 200
            assert strict.filter("user_id='0'").first().unique_products_viewed == 1
            print("PREP PASS", flush=True)
            from modelling import train_models, evaluate

            train_models(spark, root, True)
            evaluate(spark, root, True)
            metrics = json.loads((root / "results/metrics.json").read_text())
            week = metrics["weeks"][0]
            assert week["reviewed"] == max(1, week["customers"] // 10)
            matrix = metrics["metrics"]
            assert sum(matrix[k] for k in ("tn", "fp", "fn", "tp")) == week["customers"]
            print("SMOKE PASS")
        finally:
            spark.stop()
