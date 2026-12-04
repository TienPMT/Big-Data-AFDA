"""Core Analytics (Block 3): Spark SQL & Broadcast Join trên 61.55M chuyến bay sạch.

Chạy từ thư mục spark/:
  docker compose exec -T spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
    --conf spark.executor.memory=3g --conf spark.executor.cores=3 \
    --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16 \
    /opt/spark/work-dir/jobs/02_aggregate.py
"""
import csv
import os
import time
from itertools import chain
from pyspark.sql import DataFrame, SparkSession, functions as F

CLEAN_DIR = "hdfs://namenode:9000/data/clean/flights"
AIRPORTS_CSV = "hdfs://namenode:9000/data/raw/lookup/airports.csv"
AIRLINES_CSV = "hdfs://namenode:9000/data/raw/lookup/airlines.csv"
HDFS_ANALYTICS_DIR = "hdfs://namenode:9000/data/analytics"
HOST_ANALYTICS_DIR = "/opt/spark/work-dir/exports/analytics"

LEGACY_CARRIER_NAMES = {
    "9E": "Endeavor Air Inc.",
    "AA": "American Airlines Inc.",
    "AS": "Alaska Airlines Inc.",
    "B6": "JetBlue Airways",
    "C5": "CommutAir",
    "CO": "Continental Air Lines Inc.",
    "CP": "Compass Airlines",
    "DL": "Delta Air Lines Inc.",
    "EV": "ExpressJet Airlines Inc.",
    "F9": "Frontier Airlines Inc.",
    "FL": "AirTran Airways Corporation",
    "G4": "Allegiant Air",
    "G7": "GoJet Airlines",
    "HA": "Hawaiian Airlines Inc.",
    "KS": "Peninsula Airways Inc.",
    "MQ": "Envoy Air (American Eagle)",
    "NK": "Spirit Air Lines",
    "NW": "Northwest Airlines Inc.",
    "OH": "PSA Airlines Inc.",
    "OO": "SkyWest Airlines Inc.",
    "QX": "Horizon Air",
    "UA": "United Air Lines Inc.",
    "US": "US Airways Inc.",
    "VX": "Virgin America",
    "WN": "Southwest Airlines Co.",
    "XE": "ExpressJet Airlines (Continental)",
    "YV": "Mesa Airlines Inc.",
    "YX": "Midwest / Republic Airline",
    "ZW": "Air Wisconsin Airlines Corp",
}

CAUSE_COLS = [
    ("carrier_delay", "carrier"),
    ("weather_delay", "weather"),
    ("nas_delay", "nas"),
    ("security_delay", "security"),
    ("late_aircraft_delay", "late_aircraft"),
]


def safe_pct(numerator_col, denominator_col, digits: int = 2):
    """Compute percentage guarded against zero/null denominator."""
    return F.round(
        F.when(denominator_col > 0, numerator_col * 100.0 / denominator_col).otherwise(0.0),
        digits,
    )


def build_cause_agg_exprs():
    """Return sum aggregations for all 5 delay-cause columns."""
    return [
        F.round(F.sum(F.coalesce(F.col(col_name), F.lit(0.0))), 1).alias(f"{short}_delay_min")
        for col_name, short in CAUSE_COLS
    ]


def add_cause_share_columns(df: DataFrame, prefix: str = "pct_", suffix: str = "") -> DataFrame:
    """Add total_cause_delay_min and percentage shares for all 5 delay causes."""
    total_expr = sum(F.col(f"{short}_delay_min") for _, short in CAUSE_COLS)
    df = df.withColumn("total_cause_delay_min", F.round(total_expr, 1))
    for _, short in CAUSE_COLS:
        df = df.withColumn(
            f"{prefix}{short}{suffix}",
            safe_pct(F.col(f"{short}_delay_min"), F.col("total_cause_delay_min")),
        )
    return df


def base_flight_metrics():
    """Common flight KPI aggregations reused across yearly/airport/airline/route tables."""
    return [
        F.count("*").alias("total_flights"),
        F.sum(F.when(F.col("cancelled") == 1, 1).otherwise(0)).alias("cancelled_flights"),
        F.sum(F.when(F.col("diverted") == 1, 1).otherwise(0)).alias("diverted_flights"),
        F.sum(F.when(F.col("is_delayed_15") == 1, 1).otherwise(0)).alias("delayed_15_flights"),
        F.sum(F.when(F.col("is_severe_event") == 1, 1).otherwise(0)).alias("severe_event_flights"),
        F.round(F.avg("dep_delay"), 2).alias("avg_dep_delay"),
        F.round(F.avg("arr_delay"), 2).alias("avg_arr_delay"),
    ]


def add_rate_columns(df: DataFrame) -> DataFrame:
    """Attach standardized pct_cancelled, pct_delayed_15, pct_severe_event."""
    non_cancelled = F.col("total_flights") - F.col("cancelled_flights")
    return (
        df.withColumn("pct_cancelled", safe_pct(F.col("cancelled_flights"), F.col("total_flights")))
        .withColumn("pct_delayed_15", safe_pct(F.col("delayed_15_flights"), non_cancelled))
        .withColumn("pct_severe_event", safe_pct(F.col("severe_event_flights"), F.col("total_flights")))
    )


def write_analytics_table(df: DataFrame, name: str) -> list:
    """Write DataFrame to HDFS Parquet and export a clean single CSV to host exports/."""
    t0 = time.time()
    hdfs_path = f"{HDFS_ANALYTICS_DIR}/{name}"
    df.coalesce(1).write.mode("overwrite").parquet(hdfs_path)

    rows = df.collect()
    csv_path = os.path.join(HOST_ANALYTICS_DIR, f"{name}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(df.columns)
        for r in rows:
            writer.writerow([r[c] for c in df.columns])

    print(f"[ANALYTICS] {name:<22} -> {len(rows):>6,} rows | {round(time.time() - t0, 2):>5.2f}s | {csv_path}")
    return rows


def main():
    t_start = time.time()
    os.makedirs(HOST_ANALYTICS_DIR, exist_ok=True)

    spark = SparkSession.builder.appName("02-aggregate-flights").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
        flights = spark.read.parquet(CLEAN_DIR)
        airports = spark.read.option("header", True).option("inferSchema", True).csv(AIRPORTS_CSV)
        airlines = spark.read.option("header", True).option("inferSchema", True).csv(AIRLINES_CSV)

        airports_b = F.broadcast(
            airports.select(
                F.trim(F.col("IATA_CODE")).alias("iata_code"),
                F.col("AIRPORT").alias("airport_name"),
                F.col("CITY").alias("city"),
                F.col("STATE").alias("state"),
                F.col("COUNTRY").alias("country"),
                F.col("LATITUDE").cast("double").alias("latitude"),
                F.col("LONGITUDE").cast("double").alias("longitude"),
            )
        )
        airlines_b = F.broadcast(
            airlines.select(
                F.trim(F.col("IATA_CODE")).alias("iata_code"),
                F.col("AIRLINE").alias("airline_name_lookup"),
            )
        )
        fallback_map = F.create_map([F.lit(x) for x in chain.from_iterable(LEGACY_CARRIER_NAMES.items())])

        # 1. kpi_yearly
        kpi_yearly_df = add_rate_columns(
            flights.groupBy("year").agg(
                *base_flight_metrics(),
                F.round(F.avg("distance"), 1).alias("avg_distance"),
            )
        ).select(
            "year",
            "total_flights",
            "cancelled_flights",
            "diverted_flights",
            "delayed_15_flights",
            "severe_event_flights",
            "pct_cancelled",
            "pct_delayed_15",
            "pct_severe_event",
            "avg_dep_delay",
            "avg_arr_delay",
            "avg_distance",
        ).orderBy("year")
        kpi_rows = write_analytics_table(kpi_yearly_df, "kpi_yearly")

        # 2. delay_causes_yearly
        has_cause_cond = (
            F.col("carrier_delay").isNotNull()
            | F.col("weather_delay").isNotNull()
            | F.col("nas_delay").isNotNull()
            | F.col("security_delay").isNotNull()
            | F.col("late_aircraft_delay").isNotNull()
        )
        causes_df = add_cause_share_columns(
            flights.filter(has_cause_cond)
            .groupBy("year")
            .agg(
                F.count("*").alias("delayed_flights_with_cause"),
                *build_cause_agg_exprs(),
            )
        ).orderBy("year")
        cause_rows = write_analytics_table(causes_df, "delay_causes_yearly")

        # 3. airport_stats
        airport_df = (
            add_rate_columns(
                flights.groupBy("origin").agg(*base_flight_metrics())
            )
            .join(airports_b, F.col("origin") == airports_b["iata_code"], "left")
            .select(
                "origin",
                "airport_name",
                "city",
                "state",
                "country",
                "latitude",
                "longitude",
                "total_flights",
                "cancelled_flights",
                "delayed_15_flights",
                "severe_event_flights",
                "pct_cancelled",
                "pct_delayed_15",
                "pct_severe_event",
                "avg_dep_delay",
                "avg_arr_delay",
            )
            .orderBy(F.desc("total_flights"))
        )
        airport_rows = write_analytics_table(airport_df, "airport_stats")

        # 4. airline_stats
        airline_agg = add_rate_columns(
            flights.groupBy("op_carrier").agg(
                *base_flight_metrics(),
                *build_cause_agg_exprs(),
            )
        )
        airline_df = add_cause_share_columns(
            airline_agg.join(airlines_b, F.col("op_carrier") == airlines_b["iata_code"], "left")
            .withColumn(
                "airline_name",
                F.coalesce(
                    F.col("airline_name_lookup"),
                    fallback_map[F.col("op_carrier")],
                    F.col("op_carrier"),
                ),
            ),
            prefix="pct_",
            suffix="_cause",
        ).select(
            "op_carrier",
            "airline_name",
            "total_flights",
            "cancelled_flights",
            "delayed_15_flights",
            "severe_event_flights",
            "pct_cancelled",
            "pct_delayed_15",
            "pct_severe_event",
            "avg_arr_delay",
            "carrier_delay_min",
            "weather_delay_min",
            "nas_delay_min",
            "security_delay_min",
            "late_aircraft_delay_min",
            "pct_carrier_cause",
            "pct_weather_cause",
            "pct_nas_cause",
            "pct_security_cause",
            "pct_late_aircraft_cause",
        ).orderBy(F.desc("total_flights"))
        airline_rows = write_analytics_table(airline_df, "airline_stats")

        # 5. time_heatmap
        heatmap_df = (
            add_rate_columns(
                flights.filter(F.col("dep_hour").between(0, 23))
                .groupBy("day_of_week", "dep_hour")
                .agg(*base_flight_metrics())
            )
            .select(
                "day_of_week",
                "dep_hour",
                "total_flights",
                "delayed_15_flights",
                "severe_event_flights",
                "pct_delayed_15",
                "pct_severe_event",
                "avg_dep_delay",
                "avg_arr_delay",
            )
            .orderBy("day_of_week", "dep_hour")
        )
        write_analytics_table(heatmap_df, "time_heatmap")

        # 6. top_routes (>= 1,000 flights in 10 years)
        orig_airports = airports_b.alias("oa")
        dest_airports = airports_b.alias("da")
        routes_df = (
            add_rate_columns(
                flights.groupBy("origin", "dest")
                .agg(
                    *base_flight_metrics(),
                    F.round(F.avg("distance"), 1).alias("avg_distance"),
                )
                .filter(F.col("total_flights") >= 1000)
            )
            .join(orig_airports, F.col("origin") == F.col("oa.iata_code"), "left")
            .join(dest_airports, F.col("dest") == F.col("da.iata_code"), "left")
            .select(
                "origin",
                "dest",
                F.col("oa.city").alias("origin_city"),
                F.col("oa.state").alias("origin_state"),
                F.col("da.city").alias("dest_city"),
                F.col("da.state").alias("dest_state"),
                "total_flights",
                "cancelled_flights",
                "delayed_15_flights",
                "severe_event_flights",
                "pct_cancelled",
                "pct_delayed_15",
                "pct_severe_event",
                "avg_arr_delay",
                "avg_distance",
            )
            .orderBy(F.desc("total_flights"))
        )
        write_analytics_table(routes_df, "top_routes")

        # 7. cancellation_reasons
        cancel_reason_expr = (
            F.when(F.col("cancellation_code") == "A", F.lit("Carrier"))
            .when(F.col("cancellation_code") == "B", F.lit("Weather"))
            .when(F.col("cancellation_code") == "C", F.lit("National Air System (NAS)"))
            .when(F.col("cancellation_code") == "D", F.lit("Security"))
            .otherwise(F.lit("Unknown"))
        )
        cancel_df = (
            flights.filter(F.col("cancelled") == 1)
            .withColumn("cancellation_reason", cancel_reason_expr)
            .groupBy("year", "month", "cancellation_code", "cancellation_reason")
            .agg(F.count("*").alias("cancelled_flights"))
            .orderBy("year", "month", "cancellation_code")
        )
        write_analytics_table(cancel_df, "cancellation_reasons")

        # 8. extreme_days (Top 30 days with highest severe/cancelled rate)
        extreme_base = (
            flights.groupBy("fl_date")
            .agg(
                F.count("*").alias("total_flights"),
                F.sum(F.when(F.col("cancelled") == 1, 1).otherwise(0)).alias("cancelled_flights"),
                F.sum(F.when(F.col("is_severe_event") == 1, 1).otherwise(0)).alias("severe_event_flights"),
                F.round(F.sum(F.coalesce(F.col("weather_delay"), F.lit(0.0))), 1).alias("weather_delay_min"),
                F.sum(F.when(F.col("cancellation_code") == "A", 1).otherwise(0)).alias("_c_a"),
                F.sum(F.when(F.col("cancellation_code") == "B", 1).otherwise(0)).alias("_c_b"),
                F.sum(F.when(F.col("cancellation_code") == "C", 1).otherwise(0)).alias("_c_c"),
                F.sum(F.when(F.col("cancellation_code") == "D", 1).otherwise(0)).alias("_c_d"),
            )
            .withColumn("pct_cancelled", safe_pct(F.col("cancelled_flights"), F.col("total_flights")))
            .withColumn("pct_severe_event", safe_pct(F.col("severe_event_flights"), F.col("total_flights")))
        )
        max_c = F.greatest(F.col("_c_a"), F.col("_c_b"), F.col("_c_c"), F.col("_c_d"))
        dominant_expr = (
            F.when(max_c == 0, F.lit("None"))
            .when(F.col("_c_b") == max_c, F.lit("Weather"))
            .when(F.col("_c_a") == max_c, F.lit("Carrier"))
            .when(F.col("_c_c") == max_c, F.lit("National Air System (NAS)"))
            .otherwise(F.lit("Security"))
        )
        extreme_days_df = (
            extreme_base.withColumn("dominant_cancel_reason", dominant_expr)
            .select(
                "fl_date",
                "total_flights",
                "cancelled_flights",
                "severe_event_flights",
                "pct_cancelled",
                "pct_severe_event",
                "weather_delay_min",
                "dominant_cancel_reason",
            )
            .orderBy(F.desc("pct_severe_event"), F.desc("pct_cancelled"))
            .limit(30)
        )
        write_analytics_table(extreme_days_df, "extreme_days")

        # 9. domino_hourly (Hourly cascade delay effect 0-23)
        domino_base = (
            flights.filter(F.col("dep_hour").isNotNull())
            .groupBy("dep_hour")
            .agg(
                F.round(F.avg(F.coalesce(F.col("late_aircraft_delay"), F.lit(0.0))), 2).alias("avg_late_aircraft_min"),
                F.round(F.avg(F.coalesce(F.col("carrier_delay"), F.lit(0.0))), 2).alias("avg_carrier_min"),
                F.round(F.avg(F.coalesce(F.col("nas_delay"), F.lit(0.0))), 2).alias("avg_nas_min"),
                F.round(F.avg(F.coalesce(F.col("weather_delay"), F.lit(0.0))), 2).alias("avg_weather_min"),
                F.round(F.avg(F.coalesce(F.col("security_delay"), F.lit(0.0))), 2).alias("avg_security_min"),
            )
        )
        total_hourly_avg = (
            F.col("avg_late_aircraft_min")
            + F.col("avg_carrier_min")
            + F.col("avg_nas_min")
            + F.col("avg_weather_min")
            + F.col("avg_security_min")
        )
        domino_hourly_df = (
            domino_base.withColumn(
                "pct_late_aircraft_share",
                safe_pct(F.col("avg_late_aircraft_min"), total_hourly_avg),
            )
            .orderBy("dep_hour")
        )
        write_analytics_table(domino_hourly_df, "domino_hourly")

        # Concise insights summary
        total_flights_sum = sum(int(r["total_flights"]) for r in kpi_rows)
        tot_carrier = sum(float(r["carrier_delay_min"]) for r in cause_rows)
        tot_weather = sum(float(r["weather_delay_min"]) for r in cause_rows)
        tot_nas = sum(float(r["nas_delay_min"]) for r in cause_rows)
        tot_security = sum(float(r["security_delay_min"]) for r in cause_rows)
        tot_late_ac = sum(float(r["late_aircraft_delay_min"]) for r in cause_rows)
        tot_all_causes = max(tot_carrier + tot_weather + tot_nas + tot_security + tot_late_ac, 1.0)

        print("\n=== BLOCK 3 SUMMARY ===")
        print(f"Elapsed total : {round(time.time() - t_start, 2)}s")
        print(f"Total flights : {total_flights_sum:,}")
        print(
            "10-yr Delay Causes: "
            f"LateAircraft={tot_late_ac*100/tot_all_causes:.2f}%, "
            f"Carrier={tot_carrier*100/tot_all_causes:.2f}%, "
            f"NAS={tot_nas*100/tot_all_causes:.2f}%, "
            f"Weather={tot_weather*100/tot_all_causes:.2f}%, "
            f"Security={tot_security*100/tot_all_causes:.2f}%"
        )
        print("Top 5 busiest airports:")
        for r in airport_rows[:5]:
            print(
                f"  {r['origin']} ({r['city']}, {r['state']}): "
                f"flights={int(r['total_flights']):,}, delay15={r['pct_delayed_15']}%, severe={r['pct_severe_event']}%"
            )
        print("Top 5 carriers by volume:")
        for r in airline_rows[:5]:
            print(
                f"  {r['op_carrier']} ({r['airline_name']}): "
                f"flights={int(r['total_flights']):,}, delay15={r['pct_delayed_15']}%, cancel={r['pct_cancelled']}%"
            )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
