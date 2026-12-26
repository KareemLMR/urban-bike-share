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

    routes = (
        df.filter(
            F.col("start_station_id").isNotNull()
            & F.col("end_station_id").isNotNull()
        )
        .groupBy("start_station_id", "end_station_id")
        .agg(F.count(F.lit(1)).alias("trip_count"))
    )

    top_20_routes = routes.orderBy(F.col("trip_count").desc()).limit(20)
    busy_start_stations = (
        routes.groupBy("start_station_id")
        .agg(F.sum("trip_count").alias("total_departures"))
        .orderBy(F.col("total_departures").desc())
        .limit(50)
    )

    dest_window = Window.partitionBy("start_station_id").orderBy(
        F.col("trip_count").desc(), F.col("end_station_id").asc()
    )

    top_3_per_busy_start = (
        routes.join(F.broadcast(busy_start_stations.select("start_station_id")), on="start_station_id", how="inner")
        .withColumn("rank", F.row_number().over(dest_window))
        .filter(F.col("rank") <= 3)
        .orderBy(F.col("start_station_id").asc(), F.col("rank").asc())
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

    print("=== Top 3 Destinations for Each of the 50 Busiest Start Stations ===")
    top_3_per_busy_start.show(150, truncate=False)


    hdfs_base = os.environ.get("HDFS_DEFAULT_FS", "").rstrip("/")
    results_base = os.environ.get(
        "CITIBIKE_RESULTS_DIR",
        f"{hdfs_base}/user/hadoop/results" if hdfs_base else "",
    ).rstrip("/")

    if not results_base:
        raise RuntimeError(
            "Set CITIBIKE_RESULTS_DIR or HDFS_DEFAULT_FS (e.g. via `source scripts/env.sh`)."
        )

    routes_out = os.environ.get("CITIBIKE_ROUTES_OUT", f"{results_base}/parquet/routes")
    top_20_routes_out = os.environ.get(
        "CITIBIKE_TOP_20_ROUTES_OUT", f"{results_base}/parquet/top_20_routes"
    )
    top_busy_start_dests_out = os.environ.get(
        "CITIBIKE_TOP_BUSY_START_DESTS_OUT",
        f"{results_base}/parquet/top_50_busy_starts_top3_dests",
    )

    top_20_routes_csv_out = os.environ.get(
        "CITIBIKE_TOP_20_ROUTES_CSV_OUT", f"{results_base}/reports_csv/top_20_routes"
    )
    top_busy_start_dests_csv_out = os.environ.get(
        "CITIBIKE_TOP_BUSY_START_DESTS_CSV_OUT",
        f"{results_base}/reports_csv/top_50_busy_starts_top3_dests",
    )

    (
        routes
        .write.mode("overwrite")
        .parquet(routes_out)
    )

    (
        top_20_routes
        .write.mode("overwrite")
        .parquet(top_20_routes_out)
    )

    (
        top_3_per_busy_start
        .write.mode("overwrite")
        .parquet(top_busy_start_dests_out)
    )

    (
        top_20_routes.coalesce(1)
        .write.mode("overwrite")
        .option("header", "true")
        .csv(top_20_routes_csv_out)
    )

    (
        top_3_per_busy_start.coalesce(1)
        .write.mode("overwrite")
        .option("header", "true")
        .csv(top_busy_start_dests_csv_out)
    )

    routes.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
