import os
import sys
from pathlib import Path
from pyspark.sql import SparkSession

# Ensure Spark uses your active .venv Python 3.11 interpreter on Windows
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# Resolve paths safely from the project root folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = PROJECT_ROOT / "dataset" / "events_balanced_48600.csv"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed" / "01_ingested_raw_parquet"

# Safety checks so your raw dataset folder can NEVER be deleted
if not INPUT_CSV.is_file():
    raise FileNotFoundError(f"Input CSV not found at: {INPUT_CSV}")

if OUTPUT_DIR.resolve() in (INPUT_CSV.resolve(), INPUT_CSV.resolve().parent):
    raise ValueError("Safety Error: OUTPUT_DIR must be a separate subfolder, not 'dataset'!")

spark = SparkSession.builder \
    .appName("Step1_Data_Ingestion") \
    .master("local[*]") \
    .config("spark.sql.shuffle.partitions", "4") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

try:
    raw_df = spark.read.csv(str(INPUT_CSV), header=True, inferSchema=True)
    print(f"[Step 1] Total Raw Rows Loaded: {raw_df.count()}")
    raw_df.printSchema()

    raw_df.write.mode("overwrite").parquet(str(OUTPUT_DIR))
    print(f"[Step 1] Saved Parquet safely to: {OUTPUT_DIR}")
finally:
    spark.stop()