"""Core ETL (Block 2): Làm sạch dataset Kaggle 2009-2018 từ HDFS và ghi Parquet phân vùng theo year.

Chạy từ thư mục spark/:
  - Test 1 năm:
    docker compose exec -T spark-master /opt/spark/bin/spark-submit \
      --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
      --conf spark.executor.memory=3g --conf spark.executor.cores=3 \
      --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16 \
      /opt/spark/work-dir/jobs/01_clean.py --years 2018

  - Audit + xuất sample_clean.parquet (100k dòng):
    docker compose exec -T spark-master /opt/spark/bin/spark-submit ... \
      /opt/spark/work-dir/jobs/01_clean.py --audit-only
"""
import argparse
import json
import os
import time
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DateType, DoubleType, IntegerType, StringType, StructField, StructType

RAW_DIR = "hdfs://namenode:9000/data/raw/flights"
CLEAN_DIR = "hdfs://namenode:9000/data/clean/flights"
EXPORTS_DIR = "/opt/spark/work-dir/exports"
SAMPLE_OUT_URI = f"file://{EXPORTS_DIR}/sample_clean.parquet"
AUDIT_OUT_PATH = f"{EXPORTS_DIR}/etl_audit.json"

ALL_YEARS = [str(y) for y in range(2009, 2019)]

RAW_SCHEMA = StructType([
    StructField("FL_DATE", DateType(), True),
    StructField("OP_CARRIER", StringType(), True),
    StructField("OP_CARRIER_FL_NUM", DoubleType(), True),
    StructField("ORIGIN", StringType(), True),
    StructField("DEST", StringType(), True),
    StructField("CRS_DEP_TIME", DoubleType(), True),
    StructField("DEP_TIME", DoubleType(), True),
    StructField("DEP_DELAY", DoubleType(), True),
    StructField("TAXI_OUT", DoubleType(), True),
    StructField("WHEELS_OFF", DoubleType(), True),
    StructField("WHEELS_ON", DoubleType(), True),
    StructField("TAXI_IN", DoubleType(), True),
    StructField("CRS_ARR_TIME", DoubleType(), True),
    StructField("ARR_TIME", DoubleType(), True),
    StructField("ARR_DELAY", DoubleType(), True),
    StructField("CANCELLED", DoubleType(), True),
    StructField("CANCELLATION_CODE", StringType(), True),
    StructField("DIVERTED", DoubleType(), True),
    StructField("CRS_ELAPSED_TIME", DoubleType(), True),
    StructField("ACTUAL_ELAPSED_TIME", DoubleType(), True),
    StructField("AIR_TIME", DoubleType(), True),
    StructField("DISTANCE", DoubleType(), True),
    StructField("CARRIER_DELAY", DoubleType(), True),
    StructField("WEATHER_DELAY", DoubleType(), True),
    StructField("NAS_DELAY", DoubleType(), True),
    StructField("SECURITY_DELAY", DoubleType(), True),
    StructField("LATE_AIRCRAFT_DELAY", DoubleType(), True),
    StructField("Unnamed: 27", StringType(), True),
])

RENAME_MAP = {
    "FL_DATE": "fl_date",
    "OP_CARRIER": "op_carrier",
    "OP_CARRIER_FL_NUM": "op_carrier_fl_num",
    "ORIGIN": "origin",
    "DEST": "dest",
    "CRS_DEP_TIME": "crs_dep_time",
    "DEP_TIME": "dep_time",
    "DEP_DELAY": "dep_delay",
    "TAXI_OUT": "taxi_out",
    "WHEELS_OFF": "wheels_off",
    "WHEELS_ON": "wheels_on",
    "TAXI_IN": "taxi_in",
    "CRS_ARR_TIME": "crs_arr_time",
    "ARR_TIME": "arr_time",
    "ARR_DELAY": "arr_delay",
    "CANCELLED": "cancelled",
    "CANCELLATION_CODE": "cancellation_code",
    "DIVERTED": "diverted",
    "CRS_ELAPSED_TIME": "crs_elapsed_time",
    "ACTUAL_ELAPSED_TIME": "actual_elapsed_time",
    "AIR_TIME": "air_time",
    "DISTANCE": "distance",
    "CARRIER_DELAY": "carrier_delay",
    "WEATHER_DELAY": "weather_delay",
    "NAS_DELAY": "nas_delay",
    "SECURITY_DELAY": "security_delay",
    "LATE_AIRCRAFT_DELAY": "late_aircraft_delay",
}

INT_COLUMNS = [
    "op_carrier_fl_num",
    "crs_dep_time",
    "dep_time",
    "wheels_off",
    "wheels_on",
    "crs_arr_time",
    "arr_time",
    "cancelled",
    "diverted",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Clean Kaggle 2009-2018 flight data on Spark.")
    parser.add_argument(
        "--years",
        default="all",
        help="Comma-separated years (e.g. 2018 or 2009,2010) or 'all' (default: all).",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Skip ETL write and run audit + 100k sample export from /data/clean/flights/.",
    )
    return parser.parse_args()


def clean_years(spark: SparkSession, years: list[str]) -> float:
    t0 = time.time()
    input_paths = [f"{RAW_DIR}/{y}.csv" for y in years]
    print(f"[ETL] Reading {len(input_paths)} CSV file(s): {', '.join(years)}")

    df = (
        spark.read.option("header", True)
        .option("mode", "DROPMALFORMED")
        .schema(RAW_SCHEMA)
        .csv(input_paths)
        .drop("Unnamed: 27")
    )

    for old_name, new_name in RENAME_MAP.items():
        df = df.withColumnRenamed(old_name, new_name)

    for col_name in INT_COLUMNS:
        df = df.withColumn(col_name, F.col(col_name).cast(IntegerType()))

    df = (
        df.withColumn("op_carrier", F.trim(F.col("op_carrier")))
        .withColumn("origin", F.trim(F.col("origin")))
        .withColumn("dest", F.trim(F.col("dest")))
        .withColumn(
            "cancellation_code",
            F.when(F.trim(F.col("cancellation_code")) == "", F.lit(None).cast(StringType()))
            .otherwise(F.trim(F.col("cancellation_code"))),
        )
    )

    df = df.filter(
        (F.col("fl_date") >= F.lit("2009-01-01"))
        & (F.col("fl_date") <= F.lit("2018-12-31"))
        & F.col("op_carrier").isNotNull()
        & (F.col("op_carrier") != "")
        & F.col("origin").isNotNull()
        & (F.col("origin") != "")
        & F.col("dest").isNotNull()
        & (F.col("dest") != "")
    )

    df_clean = (
        df.withColumn("year", F.year("fl_date"))
        .withColumn("month", F.month("fl_date"))
        .withColumn("day_of_month", F.dayofmonth("fl_date"))
        .withColumn("day_of_week", ((F.dayofweek("fl_date") + 5) % 7) + 1)
        .withColumn(
            "dep_hour",
            F.when(F.col("crs_dep_time").isNull(), F.lit(None).cast(IntegerType()))
            .when(F.col("crs_dep_time") >= 2400, F.lit(0))
            .otherwise((F.col("crs_dep_time") / 100).cast(IntegerType())),
        )
        .withColumn(
            "is_delayed_15",
            F.when(F.col("cancelled") == 1, F.lit(None).cast(IntegerType()))
            .when(F.col("arr_delay") >= 15, F.lit(1))
            .when(F.col("arr_delay").isNotNull(), F.lit(0))
            .otherwise(F.lit(None).cast(IntegerType())),
        )
        .withColumn(
            "is_severe_event",
            F.when((F.col("cancelled") == 1) | (F.col("arr_delay") >= 60), F.lit(1))
            .when(F.col("arr_delay").isNotNull(), F.lit(0))
            .otherwise(F.lit(None).cast(IntegerType())),
        )
    )

    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
    spark.conf.set("spark.sql.parquet.compression.codec", "snappy")

    (
        df_clean.repartition(4, "year")
        .write.mode("overwrite")
        .partitionBy("year")
        .parquet(CLEAN_DIR)
    )
    elapsed = round(time.time() - t0, 2)
    print(f"[ETL] Finished writing {years} to {CLEAN_DIR} in {elapsed}s")
    return elapsed


def run_audit_and_sample(spark: SparkSession) -> None:
    t0 = time.time()
    print(f"[AUDIT] Reading clean Parquet from {CLEAN_DIR}")
    df = spark.read.parquet(CLEAN_DIR)

    yearly_rows = (
        df.groupBy("year")
        .agg(
            F.count("*").alias("total_flights"),
            F.sum(F.when(F.col("cancelled") == 1, 1).otherwise(0)).alias("cancelled_flights"),
            F.sum(F.when(F.col("is_delayed_15") == 1, 1).otherwise(0)).alias("delayed_15_flights"),
            F.sum(F.when(F.col("is_severe_event") == 1, 1).otherwise(0)).alias("severe_event_flights"),
            F.round(F.avg("arr_delay"), 2).alias("avg_arr_delay"),
        )
        .orderBy("year")
        .collect()
    )

    yearly_summary = []
    total_rows = 0
    total_cancelled = 0
    total_delayed = 0
    total_severe = 0

    for row in yearly_rows:
        n = int(row["total_flights"])
        c = int(row["cancelled_flights"] or 0)
        d = int(row["delayed_15_flights"] or 0)
        s = int(row["severe_event_flights"] or 0)
        non_cancelled = max(n - c, 1)
        total_rows += n
        total_cancelled += c
        total_delayed += d
        total_severe += s
        yearly_summary.append({
            "year": int(row["year"]),
            "total_flights": n,
            "cancelled_flights": c,
            "delayed_15_flights": d,
            "severe_event_flights": s,
            "avg_arr_delay": float(row["avg_arr_delay"]) if row["avg_arr_delay"] is not None else None,
            "pct_cancelled": round(c * 100.0 / max(n, 1), 2),
            "pct_delayed_15": round(d * 100.0 / non_cancelled, 2),
            "pct_severe_event": round(s * 100.0 / max(n, 1), 2),
        })

    key_cols = [
        "fl_date",
        "op_carrier",
        "origin",
        "dest",
        "dep_delay",
        "arr_delay",
        "carrier_delay",
        "cancellation_code",
        "is_delayed_15",
        "is_severe_event",
    ]
    null_row = df.select([F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in key_cols]).collect()[0]
    null_counts = {c: int(null_row[c] or 0) for c in key_cols}

    os.makedirs(EXPORTS_DIR, exist_ok=True)
    audit_payload = {
        "total_rows": total_rows,
        "total_cancelled": total_cancelled,
        "total_delayed_15": total_delayed,
        "total_severe_events": total_severe,
        "overall_pct_cancelled": round(total_cancelled * 100.0 / max(total_rows, 1), 2),
        "overall_pct_delayed_15": round(total_delayed * 100.0 / max(total_rows - total_cancelled, 1), 2),
        "overall_pct_severe_event": round(total_severe * 100.0 / max(total_rows, 1), 2),
        "null_counts": null_counts,
        "yearly_summary": yearly_summary,
    }
    with open(AUDIT_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    print("\n=== DATA QUALITY AUDIT SUMMARY ===")
    print(f"Total rows: {total_rows:,} | Cancelled: {total_cancelled:,} ({audit_payload['overall_pct_cancelled']}%) "
          f"| Delayed >=15m: {total_delayed:,} ({audit_payload['overall_pct_delayed_15']}%) "
          f"| Severe Events: {total_severe:,} ({audit_payload['overall_pct_severe_event']}%)")
    for ys in yearly_summary:
        print(
            f"  {ys['year']}: rows={ys['total_flights']:,}, "
            f"delay15={ys['pct_delayed_15']}%, cancel={ys['pct_cancelled']}%, "
            f"severe={ys['pct_severe_event']}%, avg_arr_delay={ys['avg_arr_delay']}m"
        )

    fraction = min(1.0, 100000.0 / max(total_rows, 1))
    print(f"\n[SAMPLE] Writing ~100k sample Parquet (fraction={fraction:.6f}) -> {SAMPLE_OUT_URI}")
    (
        df.sample(withReplacement=False, fraction=fraction, seed=42)
        .coalesce(1)
        .write.mode("overwrite")
        .parquet(SAMPLE_OUT_URI)
    )
    print(f"[AUDIT] Done in {round(time.time() - t0, 2)}s. Saved audit to {AUDIT_OUT_PATH}")


def main():
    args = parse_args()
    spark = SparkSession.builder.appName("01-clean-flights").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
        if not args.audit_only:
            years = ALL_YEARS if args.years.strip().lower() == "all" else [y.strip() for y in args.years.split(",") if y.strip()]
            clean_years(spark, years)

        if args.audit_only or args.years.strip().lower() == "all":
            run_audit_and_sample(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
