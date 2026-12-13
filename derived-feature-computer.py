from pyspark.sql import SparkSession
from pyspark.sql import functions as F

def main() -> None:
    spark = (
        SparkSession.builder
        .appName("CitibikeDerivedFeatures")
        .getOrCreate()
    )

    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv("hdfs://localhost:9000/user/hadoop/trip-data-files/*.csv")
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
        .drop("started_ts", "ended_ts", "lat1", "lon1", "lat2", "lon2")
    )

    enriched.write.mode("overwrite").option("header", "true").csv("hdfs://localhost:9000/user/hadoop/trip-data-enriched")
    spark.stop()


if __name__ == "__main__":
    main()
