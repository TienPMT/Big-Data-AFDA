"""Smoke test: chứng minh Spark đọc được dataset Kaggle 2009-2018 trên HDFS.

Chạy (từ thư mục spark/):
  docker compose exec spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --conf spark.driver.host=spark-master \
    --conf spark.executor.memory=512m \
    --conf spark.executor.cores=1 \
    /opt/spark/work-dir/jobs/00_smoke.py
"""
import sys
from pyspark.sql import SparkSession

DEFAULT_PATH = "hdfs://namenode:9000/data/raw/flights/2018.csv"
target_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH

spark = SparkSession.builder.appName("00-smoke-hdfs").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

df = spark.read.option("header", True).option("inferSchema", True).csv(target_path)

print(f"Target path   : {target_path}")
print(f"Spark version : {spark.version}")
print(f"Rows          : {df.count():,}")
print(f"Columns       : {len(df.columns)}")
df.printSchema()
df.select(
    "FL_DATE",
    "OP_CARRIER",
    "ORIGIN",
    "DEST",
    "DEP_DELAY",
    "ARR_DELAY",
    "CARRIER_DELAY",
).show(5, truncate=False)

spark.stop()
