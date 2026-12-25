import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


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

    if "trip_date" not in df.columns:
        df = df.withColumn("trip_date", F.to_date("started_at"))

    departures = (
        df.filter(F.col("start_station_id").isNotNull())
        .groupBy(F.col("start_station_id").alias("station_id"), "trip_date")
        .agg(F.count(F.lit(1)).alias("departures"))
    )

    arrivals = (
        df.filter(F.col("end_station_id").isNotNull())
        .groupBy(F.col("end_station_id").alias("station_id"), "trip_date")
        .agg(F.count(F.lit(1)).alias("arrivals"))
    )

    daily_flow = (
        departures.join(arrivals, on=["station_id", "trip_date"], how="full_outer")
        .withColumn("departures", F.coalesce(F.col("departures"), F.lit(0)))
        .withColumn("arrivals", F.coalesce(F.col("arrivals"), F.lit(0)))
        .withColumn("net_flow", F.col("arrivals") - F.col("departures"))
    )

    daily_flow.cache()

    station_avg = daily_flow.groupBy("station_id").agg(
        F.avg("net_flow").alias("avg_daily_net_flow"),
        F.sum("departures").alias("total_departures"),
        F.sum("arrivals").alias("total_arrivals"),
        F.sum("net_flow").alias("total_net_flow"),
        F.count("trip_date").alias("active_days"),
    )

    top_drain = station_avg.orderBy(F.col("avg_daily_net_flow").asc()).limit(10)
    top_fill = station_avg.orderBy(F.col("avg_daily_net_flow").desc()).limit(10)

    print("=== Top 10 Drain Stations (most negative avg daily net flow) ===")
    top_drain.show(truncate=False)

    print("=== Top 10 Fill Stations (most positive avg daily net flow) ===")
    top_fill.show(truncate=False)

    (
        daily_flow
        .repartition("trip_date")
        .write.mode("overwrite")
        .partitionBy("trip_date")
        .parquet(flow_out)
    )

    daily_flow.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
