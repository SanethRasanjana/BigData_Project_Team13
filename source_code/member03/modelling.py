"""Train using observation features only. Keep customer identifiers as strings."""

from statistics import mean
from pyspark.sql import Window, functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator

import json
from time import perf_counter
from pipeline import HISTORY, FULL, CUT, read, save, check, report


def load(spark, root, split, guide):
    df = read(spark, root / f"data/04_{split}_csv")
    if guide:
        df = df.withColumn("cutoff", F.lit(str(CUT)))
    cols = FULL if guide else FULL + ["active_days", "activity_change"]
    return df.select(
        "user_id",
        "cutoff",
        *[F.col(c).cast("double").alias(c) for c in cols + ["label"]],
    )


def rank(df):
    week = Window.partitionBy("cutoff")

    def hit(score):
        order = week.orderBy(F.desc(score), F.asc("user_id"))
        return F.row_number().over(order) <= F.col("k")

    return (
        df.withColumn("k", F.greatest(F.lit(1), F.floor(F.count("*").over(week) / 10)))
        .withColumn("shortlist", hit("risk_score"))
        .withColumn("baseline", hit("days_since_last_purchase"))
    )


def weekly(df):
    return [
        r.asDict()
        for r in df.groupBy("cutoff")
        .agg(
            F.count("*").alias("customers"),
            F.max("k").alias("reviewed"),
            F.avg("label").alias("inactivity_rate"),
            F.avg(F.when(F.col("shortlist"), F.col("label"))).alias("top10_precision"),
            F.avg(F.when(F.col("baseline"), F.col("label"))).alias("recency_precision"),
        )
        .orderBy("cutoff")
        .collect()
    ]


def score(model, df):
    return rank(
        model.transform(df).withColumn("risk_score", vector_to_array("probability")[1])
    )


def train_models(spark, root, guide):
    train = load(spark, root, "train_80" if guide else "train", guide).cache()
    train.count()
    variants = (
        {"GBT": FULL}
        if guide
        else {
            "history": HISTORY,
            "engagement": FULL + ["active_days", "activity_change"],
        }
    )
    stats = {}
    for name, cols in variants.items():
        pipeline = Pipeline(
            stages=[
                VectorAssembler(inputCols=cols, outputCol="features"),
                GBTClassifier(maxIter=30, maxDepth=5, seed=42),
            ]
        )
        start = perf_counter()
        model = pipeline.fit(train)
        elapsed = perf_counter() - start
        model.write().overwrite().save((root / f"models/model_{name}").as_uri())
        importance = model.stages[-1].featureImportances.toArray().tolist()
        stats[name] = dict(
            training_seconds=elapsed, importance=dict(zip(cols, importance))
        )
        if not guide:
            val = weekly(score(model, load(spark, root, "validation", False)))
            stats[name]["validation"] = val
            stats[name]["mean_precision"] = mean(r["top10_precision"] for r in val)
    train.unpersist()
    selected = (
        "GBT" if guide else max(stats, key=lambda name: stats[name]["mean_precision"])
    )
    report(root / "results/training.json", dict(selected=selected, models=stats))


def measures(tn, fp, fn, tp):
    def ratio(a, b):
        return a / b if b else 0.0

    neg, pos = tn + fp, tp + fn
    n = neg + pos
    check(n > 0, "Empty test set")
    p, r = ratio(tp, tp + fp), ratio(tp, pos)
    f = ratio(2 * tp, 2 * tp + fp + fn)
    return dict(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        accuracy=(tn + tp) / n,
        precision=p,
        recall=r,
        f1=f,
        weighted_precision=(pos * p + neg * ratio(tn, tn + fn)) / n,
        weighted_recall=(tp + tn) / n,
        weighted_f1=(pos * f + neg * ratio(2 * tn, 2 * tn + fp + fn)) / n,
    )


def evaluate(spark, root, guide):
    out = root / "results"
    name = json.loads((out / "training.json").read_text())["selected"]
    model = PipelineModel.load((root / f"models/model_{name}").as_uri())
    test = load(spark, root, "test_20" if guide else "test", guide)
    df = score(model, test).cache()
    counts = {
        (int(r.label), int(r.prediction)): r["count"]
        for r in df.groupBy("label", "prediction").count().collect()
    }
    metrics = measures(*(counts.get(k, 0) for k in [(0, 0), (0, 1), (1, 0), (1, 1)]))
    metrics["pr_auc"] = BinaryClassificationEvaluator(
        metricName="areaUnderPR", numBins=0
    ).evaluate(df)
    weeks = weekly(df)
    metrics["mean_weekly_top10_precision"] = mean(w["top10_precision"] for w in weeks)
    save(
        df.select(
            "user_id", "cutoff", "label", "prediction", "risk_score", "shortlist", vector_to_array("rawPrediction")[1].alias("raw_margin"), *FULL
        ).orderBy("cutoff", F.desc("risk_score"), "user_id"),
        out / "predictions_GBT_csv",
    )
    report(out / "metrics.json", dict(model=name, metrics=metrics, weeks=weeks))
    df.unpersist()
