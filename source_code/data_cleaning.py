from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_timestamp, to_date

spark = SparkSession.builder \
    .appName("Step2_Data_Cleaning_Validation") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.sql.ansi.enabled", "false") \
    .getOrCreate()

INPUT_PATH = "dataset/01_ingested_raw_csv"
OUTPUT_PATH = "dataset/02_cleaned_validated_csv"

df = spark.read.csv(INPUT_PATH, header=True, inferSchema=True)

clean_df = df \
    .withColumn("event_ts", to_timestamp(col("event_time"))) \
    .withColumn("event_date", to_date(col("event_ts"))) \
    .fillna({
        "category_code": "unknown",
        "brand": "unknown",
        "user_session": "missing_session"
    })

valid_df = clean_df.filter(
    col("user_id").isNotNull() & col("event_ts").isNotNull() & (col("price") > 0)
)

print(f"[Step 2] Valid Rows: {valid_df.count()} | Rejected: {clean_df.count() - valid_df.count()}")

valid_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(OUTPUT_PATH)
print(f"[Step 2] Saved Clean CSV to: {OUTPUT_PATH}")

spark.stop()