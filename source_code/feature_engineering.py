from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("Step3_Feature_Engineering_OptionB") \
    .config("spark.sql.shuffle.partitions", "4") \
    .getOrCreate()

INPUT_PATH = "dataset/02_cleaned_validated_csv"
OUTPUT_PATH = "dataset/03_features_labelled_csv"

valid_df = spark.read.csv(INPUT_PATH, header=True, inferSchema=True)
valid_df.createOrReplaceTempView("events")

# Option B: Predict Purchase Drop-Off (1 = Non-Buyer/Drop-off, 0 = Active Buyer)
# ZERO DATA LEAKAGE: All features are built strictly from 'view' and 'cart' events only!
features_df = spark.sql("""
WITH browse_features AS (
    SELECT
        user_id,
        COUNT(CASE WHEN event_type = 'view' THEN 1 END) AS total_views,
        COUNT(CASE WHEN event_type = 'cart' THEN 1 END) AS total_carts,
        COUNT(DISTINCT user_session) AS browse_sessions,
        ROUND(AVG(price), 2) AS avg_price_viewed,
        COUNT(DISTINCT product_id) AS unique_products_viewed,
        COUNT(DISTINCT event_date) AS active_browse_days
    FROM events
    WHERE event_type IN ('view', 'cart')
    GROUP BY user_id
),
buyers AS (
    SELECT DISTINCT user_id
    FROM events
    WHERE event_type = 'purchase'
)
SELECT
    bf.user_id,
    bf.total_views,
    bf.total_carts,
    bf.browse_sessions,
    bf.avg_price_viewed,
    bf.unique_products_viewed,
    bf.active_browse_days,
    CASE WHEN b.user_id IS NULL THEN 1 ELSE 0 END AS label
FROM browse_features bf
LEFT JOIN buyers b ON bf.user_id = b.user_id
""")

print(f"[Step 3] Total Eligible Users Saved: {features_df.count()}")
print("[Step 3] Class Distribution (0 = Active Buyer, 1 = Drop-off/Inactive):")
features_df.groupBy("label").count().show()

# Save as a single Excel-readable CSV file for Step 4
features_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(OUTPUT_PATH)
print(f"[Step 3] Saved Features CSV to: {OUTPUT_PATH}")

spark.stop()