from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("Step4_Train_Test_Split") \
    .config("spark.sql.shuffle.partitions", "4") \
    .getOrCreate()

features_df = spark.read.csv("dataset/03_features_labelled_csv", header=True, inferSchema=True)
train_df, test_df = features_df.randomSplit([0.8, 0.2], seed=42)

train_df.coalesce(1).write.mode("overwrite").option("header", "true").csv("dataset/04_train_80_csv")
test_df.coalesce(1).write.mode("overwrite").option("header", "true").csv("dataset/04_test_20_csv")

print(f"[Step 4] 80% Train: {train_df.count()} | 20% Test: {test_df.count()}")
spark.stop()