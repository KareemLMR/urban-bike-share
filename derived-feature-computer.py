from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import os

TRIP_SCHEMA = """
    ride_id STRING, rideable_type STRING, started_at TIMESTAMP, ended_at TIMESTAMP,
    start_station_name STRING, start_station_id STRING,
    end_station_name STRING, end_station_id STRING,
    start_lat DOUBLE, start_lng DOUBLE, end_lat DOUBLE, end_lng DOUBLE,
    member_casual STRING
"""

citibike_base = os.environ["CITIBIKE_INPUT_GLOB"].rstrip("/")
input_files = f"{citibike_base}/*.csv"

def main() -> None:
    spark = (
        SparkSession.builder
        .appName("CitibikeDerivedFeatures")
        .config("spark.sql.session.timeZone", "America/New_York")
        .getOrCreate()
    )

    df = (
        spark.read
        .option("header", "true")
        .schema(TRIP_SCHEMA)
        .csv(input_files)
    )

    with_ts = (
        df
        .withColumn("started_ts", F.to_timestamp("started_at"))
        .withColumn("ended_ts", F.to_timestamp("ended_at"))
        .withColumn("lat1", F.col("start_lat").cast("double"))
        .withColumn("lon1", F.col("start_lng").cast("double"))
        .withColumn("lat2", F.col("end_lat").cast("double"))
        .withColumn("lon2", F.col("end_lng").cast("double"))
    )

    earth_radius_km = 6371.0
    dlat = F.radians(F.col("lat2") - F.col("lat1"))
    dlon = F.radians(F.col("lon2") - F.col("lon1"))
    lat1_rad = F.radians(F.col("lat1"))
    lat2_rad = F.radians(F.col("lat2"))

    haversine_a = (
        F.pow(F.sin(dlat / 2.0), 2)
        + F.cos(lat1_rad) * F.cos(lat2_rad) * F.pow(F.sin(dlon / 2.0), 2)
    )

    haversine_a_clamped = F.least(F.lit(1.0), F.greatest(F.lit(0.0), haversine_a))
    distance_expr = F.lit(2.0 * earth_radius_km) * F.asin(F.sqrt(haversine_a_clamped))

    duration_min_expr = (
        F.col("ended_ts").cast("double") - F.col("started_ts").cast("double")
    ) / 60.0
    dow_expr = F.dayofweek("started_ts")
    is_weekend_expr = F.when(dow_expr.isin(1, 7), F.lit(1)).otherwise(F.lit(0))

    enriched = (
        with_ts
        .withColumn("duration_min", duration_min_expr)
        .withColumn("distance_km", distance_expr)
        .withColumn("hour_of_day", F.hour("started_ts"))
        .withColumn("day_of_week", dow_expr)
        .withColumn("is_weekend", is_weekend_expr)
        .withColumn(
            "speed_kmh",
            F.when(
                F.col("duration_min") > 0,
                F.col("distance_km") / (F.col("duration_min") / 60.0),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn("trip_date", F.to_date("started_ts"))
        .drop("started_ts", "ended_ts", "lat1", "lon1", "lat2", "lon2")
    )

    rules = {
        "bad_timestamp": F.col("duration_min").isNull(),
        "under_1_min": F.col("duration_min") < 1,
        "over_24_h": F.col("duration_min") > 24 * 60,
        "missing_station_id": F.col("start_station_id").isNull() | F.col("end_station_id").isNull(),
        "missing_coordinates": (
            F.col("start_lat").isNull() | F.col("start_lng").isNull()
            | F.col("end_lat").isNull() | F.col("end_lng").isNull()
        ),
        "over_40_kmh": F.col("speed_kmh") > 40,
    }
    rules = {name: F.coalesce(rule, F.lit(False)) for name, rule in rules.items()}

    invalid = F.lit(False)
    for rule in rules.values():
        invalid = invalid | rule

    enriched.agg(
        F.count(F.lit(1)).alias("raw_rows"),
        *[F.count(F.when(rule, 1)).alias(name) for name, rule in rules.items()],
        F.count(F.when(~invalid, 1)).alias("clean_rows"),
    ).show(vertical=True)

    (
        enriched.filter(~invalid)
        .repartition("trip_date")
        .write.mode("overwrite")
        .partitionBy("trip_date")
        .parquet("trip-data-clean")
    )
    os.environ["CITIBIKE_OUTPUT_GLOB"] = f"{citibike_base}/../trip-data-clean"
    spark.stop()


if __name__ == "__main__":
    main()
