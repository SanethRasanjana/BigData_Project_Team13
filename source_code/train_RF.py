import time
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier

spark = SparkSession.builder \
    .appName("Step5_Train_RandomForest") \
    .config("spark.sql.shuffle.partitions", "4") \
    .getOrCreate()

train_df = spark.read.csv("dataset/04_train_80_csv", header=True, inferSchema=True)

feature_cols = [
    "total_views",
    "total_carts",
    "browse_sessions",
    "avg_price_viewed",
    "unique_products_viewed",
    "active_browse_days"
]

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
rf = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, maxDepth=5, seed=42)

pipeline = Pipeline(stages=[assembler, rf])

start_time = time.time()
trained_model = pipeline.fit(train_df)
print(f"[Saneth - RF] Training Completed in {time.time() - start_time:.2f}s")

trained_model.write().overwrite().save("models/model_RF")
print("[Saneth - RF] Model saved to: models/model_RF")

spark.stop()