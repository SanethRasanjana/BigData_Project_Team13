
from pyspark.sql import SparkSession

def main():

    spark = (
        SparkSession.builder
        .appName("Team13_Spark_Connection_Test")
        .master("local[*]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    print("=" * 50)
    print("SPARK CONNECTION SUCCESSFUL")
    print("=" * 50)

    print("Spark Version:", spark.version)

    data = [
        (1, "Nipuni", "Logistic Regression"),
        (2, "Saneth", "Random Forest"),
        (3, "Kusal", "Gradient Boosted Trees")
    ]

    columns = ["member_id", "member_name", "model"]

    df = spark.createDataFrame(data, columns)

    df.show(truncate=False)

    print("Total Members:", df.count())

    spark.stop()


if __name__ == "__main__":
    main()
