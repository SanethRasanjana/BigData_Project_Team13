"""Team 13 | CIT-24-01-0427 | Predict 30-day purchase inactivity."""

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
from pyspark.sql import SparkSession, functions as F

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "dataset/events_balanced_48600.csv"
HISTORY = ["purchase_sessions", "total_spend", "days_since_last_purchase"]
FULL = [
    "total_views",
    "total_carts",
    *HISTORY[:2],
    "unique_products_viewed",
    HISTORY[2],
]
DAY = timedelta(days=1)
CUT = date(2021, 1, 15)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def report(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(values, indent=2, default=str, allow_nan=False), encoding="utf8"
    )
    print(path.name, values)


def save(df, path):
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(path.as_uri())


def read(spark, path):
    return spark.read.options(header=True, mode="FAILFAST").csv(path.as_uri())


def clean(raw):
    required = {
        "user_id",
        "event_time",
        "event_type",
        "price",
        "product_id",
        "category_code",
        "brand",
        "user_session",
    }
    check(required <= set(raw.columns), f"Missing fields: {required-set(raw.columns)}")
    df = raw
    for c in required:
        value = F.trim(F.col(c))
        df = df.withColumn(c, F.when(F.length(value) > 0, value))
    return (
        df.withColumn("event_type", F.lower("event_type"))
        .withColumn(
            "event_ts",
            F.to_timestamp(
                F.regexp_replace("event_time", r"(?i) UTC$", ""), "yyyy-MM-dd HH:mm:ss"
            ),
        )
        .withColumn("event_date", F.to_date("event_ts"))
        .withColumn("price", F.expr("try_cast(price as decimal(20,6))"))
        .withColumn(
            "rejection",
            F.when(F.col("user_id").isNull(), "missing user")
            .when(F.col("event_ts").isNull(), "invalid timestamp")
            .when(F.col("price").isNull() | (F.col("price") <= 0), "invalid price")
            .when(F.col("event_type").isNull(), "missing event type"),
        )
    )


def features(events, start, cutoff, guide):
    # Only the label uses the second window. The guide counts products across all event types.
    events.createOrReplaceTempView("events")
    products = (
        "product_id" if guide else "CASE WHEN event_type='view' THEN product_id END"
    )
    session = "coalesce(user_session,'missing_session')" if guide else "user_session"
    return events.sparkSession.sql(f"""
        WITH obs AS (
          SELECT user_id,
            count_if(event_type='view') total_views,
            count_if(event_type='cart') total_carts,
            count(DISTINCT CASE WHEN event_type='purchase' THEN {session} END) purchase_sessions,
            sum(CASE WHEN event_type='purchase' THEN price ELSE 0 END) total_spend,
            count(DISTINCT {products}) unique_products_viewed,
            datediff(DATE '{cutoff}', max(CASE WHEN event_type='purchase' THEN event_date END))
              days_since_last_purchase,
            count(DISTINCT event_date) active_days,
            count_if(event_date >= DATE '{cutoff}' - 7)
             - count_if(event_date >= DATE '{cutoff}' - 14 AND event_date < DATE '{cutoff}' - 7)
              activity_change
          FROM events WHERE event_date >= DATE '{start}' AND event_date < DATE '{cutoff}'
          GROUP BY user_id HAVING count_if(event_type='purchase') > 0
        ), repeaters AS (
          SELECT DISTINCT user_id FROM events WHERE event_type='purchase'
            AND event_date >= DATE '{cutoff}' AND event_date < DATE '{cutoff + 30*DAY}'
        )
        SELECT o.*, DATE '{cutoff}' cutoff,
          CASE WHEN r.user_id IS NULL THEN 1 ELSE 0 END label
        FROM obs o LEFT JOIN repeaters r ON o.user_id=r.user_id
    """)


def schedule(guide):
    if guide:
        return [("sample", date(2020, 12, 15), CUT)]
    weeks = []
    for name, first, count in [
        ("train", date(2019, 11, 3), 5),
        ("validation", date(2020, 1, 5), 4),
        ("test", date(2020, 3, 1), 5),
    ]:
        for i in range(count):
            cutoff = first + 7 * i * DAY
            weeks.append((name, cutoff - 30 * DAY, cutoff))
    return weeks


def prepare(spark, data, results, source, guide, step):
    raw, valid, labelled = [
        data / name
        for name in (
            "01_ingested_raw_csv",
            "02_cleaned_validated_csv",
            "03_features_labelled_csv",
        )
    ]
    if step == 1:
        check(source.exists(), f"CSV not found at {source}")
        df = read(spark, source)
        clean(df)  # schema check
        df.printSchema()
        count = df.count()
        check(count > 0, "Empty input")
        report(
            results / "input.json",
            dict(
                rows=count,
                files=len(df.inputFiles()),
                expected_sample_rows=48600 if guide else None,
            ),
        )
        save(df, raw)
    elif step == 2:
        df = clean(read(spark, raw)).cache()
        bad = df.filter("rejection is not null")
        good = df.filter("rejection is null").drop("rejection")
        counts = {r[0]: r[1] for r in bad.groupBy("rejection").count().collect()}
        missing = (
            good.select(
                *[
                    F.count_if(F.col(c).isNull()).alias(c)
                    for c in ("category_code", "brand", "user_session")
                ]
            )
            .first()
            .asDict()
        )
        n = good.count()
        check(n + sum(counts.values()) == df.count(), "Row reconciliation failed")
        report(
            results / "quality.json",
            dict(
                accepted=n,
                rejects=counts,
                missing=missing,
                events={
                    r[0]: r[1] for r in good.groupBy("event_type").count().collect()
                },
                dates=good.selectExpr(
                    "min(event_date) first_day", "max(event_date) last_day"
                )
                .first()
                .asDict(),
            ),
        )
        save(bad, data / "rejected_csv")
        check(n, "No valid events")
        good = good.fillna({"category_code": "unknown", "brand": "unknown"})
        if guide:
            good = good.fillna({"user_session": "missing_session"})
        else:
            good.write.mode("overwrite").partitionBy("event_date").parquet(
                (data / "events").as_uri()
            )
        save(good, valid)
        df.unpersist()
    elif step == 3:
        events = (
            read(spark, valid)
            .withColumn("event_date", F.to_date("event_date"))
            .withColumn("price", F.col("price").cast("decimal(20,6)"))
            if guide
            else spark.read.parquet((data / "events").as_uri())
        )
        days = {r[0] for r in events.select("event_date").distinct().collect()}
        tables = []
        for group, start, cutoff in schedule(guide):
            missing = [
                start + i * DAY
                for i in range((cutoff - start).days + 30)
                if start + i * DAY not in days
            ]
            check(
                not missing,
                f"Coverage gap for {cutoff}: {len(missing)} days, first {missing[:1]}. "
                "Check source dates and sampling before assigning labels.",
            )
            table = features(events, start, cutoff, guide)
            if guide:
                table = table.select("user_id", *FULL, "label")
            else:
                table = table.withColumn("period", F.lit(group))
            tables.append(table)
        combined = tables[0]
        for table in tables[1:]:
            combined = combined.unionByName(table)
        save(combined, labelled)
    else:
        frame = read(spark, labelled)
        keys = ["user_id"] if guide else ["user_id", "cutoff"]
        check(
            frame.count() == frame.select(*keys).distinct().count(),
            "Duplicate customer snapshot",
        )
        if guide:
            # Stabilise row order and partitioning before applying the common seed.
            train, test = (
                frame.coalesce(1)
                .sortWithinPartitions("user_id")
                .randomSplit([0.8, 0.2], 42)
            )
            check(not train.join(test, "user_id").take(1), "Customer overlap")
            groups = {"train_80": train, "test_20": test}
        else:
            groups = {
                g: frame.filter(F.col("period") == g)
                for g in ("train", "validation", "test")
            }
        stats = {}
        for key, part in groups.items():
            stats[key] = {r[0]: r[1] for r in part.groupBy("label").count().collect()}
            check(
                set(stats[key]) == {"0", "1"},
                f"{key} needs both outcomes: {stats[key]}",
            )
            save(part, data / f"04_{key}_csv")
        check(
            sum(sum(s.values()) for s in stats.values()) == frame.count(),
            "Split count mismatch",
        )
        report(results / "split.json", stats)


def session():
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("Team13-Member03")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.legacy.timeParserPolicy", "CORRECTED")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
