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

    hourly_demand = (
        df.filter(
            F.col("hour_of_day").isNotNull()
            & F.col("is_weekend").isNotNull()
            & F.col("member_casual").isNotNull()
        )
        .groupBy("is_weekend", "hour_of_day")
        .pivot("member_casual", ["casual", "member"])
        .count()
        .fillna(0)
        .orderBy("is_weekend", "hour_of_day")
    )

    counts_long = (
        df.filter(
            F.col("hour_of_day").isNotNull()
            & F.col("is_weekend").isNotNull()
            & F.col("member_casual").isNotNull()
        )
        .groupBy("is_weekend", "member_casual", "hour_of_day")
        .agg(F.count(F.lit(1)).alias("trip_count"))
    )


    peak_window = Window.partitionBy("is_weekend", "member_casual").orderBy(
        F.col("trip_count").desc(),
        F.col("hour_of_day").asc(),
    )


    peak_hours = (
        counts_long
        .withColumn("rn", F.row_number().over(peak_window))
        .filter(F.col("rn") == 1)
        .drop("rn")
        .orderBy("is_weekend", "member_casual")
    )


    hourly_demand.cache()
    print("=== Hourly Demand Profile (Weekday vs Weekend) ===")
    hourly_demand.show(48, truncate=False)

    print("=== Peak Hour per (is_weekend, member_casual) ===")
    peak_hours.show(truncate=False)

    hdfs_base = os.environ.get("HDFS_DEFAULT_FS", "").rstrip("/")

    results_base = os.environ.get(
        "CITIBIKE_RESULTS_DIR",
        f"{hdfs_base}/user/hadoop/results" if hdfs_base else "",
    ).rstrip("/")

    if not results_base:
        raise RuntimeError(
            "Set CITIBIKE_RESULTS_DIR or HDFS_DEFAULT_FS (e.g. via `source scripts/env.sh`)."
        )

    demand_profile_out = os.environ.get(
        "CITIBIKE_DEMAND_PROFILE_OUT", f"{results_base}/parquet/demand_profile"
    )
    demand_profile_csv_out = os.environ.get(
        "CITIBIKE_DEMAND_PROFILE_CSV_OUT", f"{results_base}/reports_csv/demand_profile"
    )
    hourly_demand.write.mode("overwrite").parquet(demand_profile_out)
    (
        hourly_demand.coalesce(1)
        .write.mode("overwrite")
        .option("header", "true")
        .csv(demand_profile_csv_out)
    )
    hourly_demand.unpersist()


if __name__ == "__main__":
    main()
