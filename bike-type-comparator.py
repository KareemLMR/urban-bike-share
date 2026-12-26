import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import SparkSession, Window

def main() -> None:
    input_path = os.environ.get(
        "CITIBIKE_CLEAN_OUT",
        os.environ.get("CITIBIKE_OUTPUT_GLOB", "trip-data-clean").rstrip("/"),
    )
    flow_out = os.environ.get("CITIBIKE_FLOW_OUT", "station-net-flow")

    spark = (
        SparkSession.builder
        .appName("CitibikeFlowAnalyzer")
        .config("spark.sql.session.timeZone", "America/New_York")
        .getOrCreate()
    )

    df = (
        spark.read
        .option("recursiveFileLookup", "true")
        .parquet(input_path)
    )

    if "duration_min" in df.columns:
        duration_col = "duration_min"
    elif "duration_sec" in df.columns:
        duration_col = "duration_sec"
    else:
        duration_col = "trip_duration_sec"

    distance_col = "distance_km" if "distance_km" in df.columns else "trip_distance_km"

    bike_type_comparison = (
        df.filter(
            F.col("rideable_type").isNotNull()
            & F.col("member_casual").isNotNull()
        )
        .groupBy("rideable_type", "member_casual")
        .agg(
            F.count(F.lit(1)).alias("trip_count"),
            F.avg(F.col(duration_col)).alias("mean_duration"),
            F.percentile_approx(F.col(duration_col), 0.5, 10000).alias("median_duration"),
            F.percentile_approx(F.col(duration_col), 0.9, 10000).alias("p90_duration"),
            F.avg(F.col(distance_col)).alias("mean_distance"),
        )
        .orderBy("rideable_type", "member_casual")
    )


    bike_type_comparison.cache()
    print("=== Electric vs. Classic Comparison ===")
    bike_type_comparison.show(truncate=False)

    hdfs_base = os.environ.get("HDFS_DEFAULT_FS", "").rstrip("/")
    results_base = os.environ.get(
        "CITIBIKE_RESULTS_DIR",
        f"{hdfs_base}/user/hadoop/results" if hdfs_base else "",
    ).rstrip("/")

    if not results_base:
        raise RuntimeError(
            "Set CITIBIKE_RESULTS_DIR or HDFS_DEFAULT_FS (e.g. via `source scripts/env.sh`)."
        )

    bike_type_out = os.environ.get(
        "CITIBIKE_BIKE_TYPE_OUT", f"{results_base}/parquet/bike_type_comparison"
    )
    bike_type_csv_out = os.environ.get(
        "CITIBIKE_BIKE_TYPE_CSV_OUT", f"{results_base}/reports_csv/bike_type_comparison"
    )

    bike_type_comparison.write.mode("overwrite").parquet(bike_type_out)
    (
        bike_type_comparison.coalesce(1)
        .write.mode("overwrite")
        .option("header", "true")
        .csv(bike_type_csv_out)
    )

    bike_type_comparison.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
