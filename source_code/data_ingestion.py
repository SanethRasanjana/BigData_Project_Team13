from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("Step1_Data_Ingestion") \
    .config("spark.sql.shuffle.partitions", "4") \
    .getOrCreate()

INPUT_CSV = "dataset/events_balanced_48600.csv"
OUTPUT_PATH = "dataset/01_ingested_raw_csv"

raw_df = spark.read.csv(INPUT_CSV, header=True, inferSchema=True)
print(f"[Step 1] Total Raw Rows Loaded: {raw_df.count()}")
raw_df.printSchema()

# Save as a single Excel-readable CSV file
raw_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(OUTPUT_PATH)
print(f"[Step 1] Saved CSV to: {OUTPUT_PATH}")

spark.stop()