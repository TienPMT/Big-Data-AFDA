"""Benchmark (Block 4): so sánh Spark + Parquet, Spark + CSV thô và Pandas.

Chạy từ thư mục spark/ (profile laptop 8 GB RAM):
  docker compose exec -T spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
    --conf spark.executor.memory=512m --conf spark.executor.cores=1 \
    --conf spark.cores.max=2 --conf spark.driver.memory=512m \
    --conf spark.sql.shuffle.partitions=4 \
    /opt/spark/work-dir/jobs/04_benchmark.py

Kết quả: /opt/spark/work-dir/exports/analytics/benchmark_results.csv
  method, dataset_scope, task_name, elapsed_sec, storage_gb, notes
"""
import argparse
import csv
import os
import re
import shutil
import sys
import time
import urllib.request

CLEAN_DIR = "hdfs://namenode:9000/data/clean/flights"
RAW_DIR = "hdfs://namenode:9000/data/raw/flights"
WEBHDFS_RAW = "http://namenode:9870/webhdfs/v1/data/raw/flights/{year}.csv?op=OPEN"
HOST_ANALYTICS_DIR = "/opt/spark/work-dir/exports/analytics"
OUT_PATH = os.path.join(HOST_ANALYTICS_DIR, "benchmark_results.csv")

TASK_COUNT = "count_rows"
TASK_RATE = "delay_rate_by_carrier_year"
FIELDNAMES = ["method", "dataset_scope", "task_name", "elapsed_sec", "storage_gb", "notes"]


def fs_path(spark, uri):
    return spark._jvm.org.apache.hadoop.fs.Path(uri)


def fs_summary(spark, uris):
    """Return (logical_bytes, physical_bytes) summed over HDFS paths (physical includes replication)."""
    logical = physical = 0
    hconf = spark._jsc.hadoopConfiguration()
    for uri in uris:
        path = spark._jvm.org.apache.hadoop.fs.Path(uri)
        summary = path.getFileSystem(hconf).getContentSummary(path)
        logical += int(summary.getLength())
        physical += int(summary.getSpaceConsumed())
    return logical, physical


def list_clean_years(spark):
    path = fs_path(spark, CLEAN_DIR)
    fs = path.getFileSystem(spark._jsc.hadoopConfiguration())
    if not fs.exists(path):
        sys.exit(
            f"LỖI: {CLEAN_DIR} chưa tồn tại. Hãy chạy 01_clean.py trước "
            "(ví dụ: 01_clean.py --years 2018) để tạo tầng Parquet sạch."
        )
    years = []
    for status in fs.listStatus(path):
        match = re.fullmatch(r"year=(\d{4})", status.getPath().getName())
        if match:
            years.append(match.group(1))
    if not years:
        sys.exit(f"LỖI: {CLEAN_DIR} không có partition year=YYYY nào. Chạy lại 01_clean.py.")
    return sorted(years)


def peak_rss_mb():
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def current_rss_mb():
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def download_raw_to_local(year):
    """Kéo một năm CSV thô từ HDFS về đĩa local của driver (bước chuẩn bị của cách Pandas)."""
    dest = f"/tmp/benchmark_{year}.csv"
    t0 = time.perf_counter()
    with urllib.request.urlopen(WEBHDFS_RAW.format(year=year), timeout=600) as resp:
        with open(dest, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
    return dest, time.perf_counter() - t0, os.path.getsize(dest)


PANDAS_CHUNK_ROWS = 1_000_000


def pandas_run_task(task_name, local_csv, year):
    """Pandas doc toan bo CSV theo chunk: tren laptop 8 GB, doc tron 1 luc bi OOM-kill."""
    import pandas as pd

    usecols = ["FL_DATE", "OP_CARRIER", "ARR_DELAY", "CANCELLED"]
    reader = pd.read_csv(
        local_csv,
        usecols=usecols,
        dtype={"ARR_DELAY": "float32", "CANCELLED": "float32", "OP_CARRIER": "category"},
        low_memory=False,
        chunksize=PANDAS_CHUNK_ROWS,
    )
    t0 = time.perf_counter()
    total_rows = 0
    peak_chunk_mb = 0.0
    acc = None
    for chunk in reader:
        total_rows += len(chunk)
        peak_chunk_mb = max(peak_chunk_mb, chunk.memory_usage(deep=True).sum() / 1e6)
        if task_name != TASK_COUNT:
            chunk_year = pd.to_datetime(chunk["FL_DATE"], format="%Y-%m-%d").dt.year.astype("int16")
            cancelled = chunk["CANCELLED"].fillna(0).astype("int8") == 1
            chunk = chunk.assign(year=chunk_year, cancelled=cancelled, delayed15=(~cancelled) & (chunk["ARR_DELAY"] >= 15))
            grouped = chunk.groupby(["OP_CARRIER", "year"], observed=True).agg(
                total=("year", "size"),
                cancelled=("cancelled", "sum"),
                delayed15=("delayed15", "sum"),
            )
            acc = grouped if acc is None else acc.add(grouped, fill_value=0)
    elapsed = time.perf_counter() - t0
    result_rows = total_rows if task_name == TASK_COUNT else len(acc)
    return result_rows, elapsed, peak_chunk_mb


def parquet_targets(scope_years):
    return [f"{CLEAN_DIR}/year={y}" for y in scope_years]


def raw_targets(scope_years):
    return [f"{RAW_DIR}/{y}.csv" for y in scope_years]


def spark_read_parquet(spark, targets):
    # basePath để Spark nhận diện cột partition `year` khi đọc từng thư mục year=YYYY.
    return spark.read.option("basePath", CLEAN_DIR).parquet(*targets)


def spark_read_raw_csv(spark, targets):
    return spark.read.option("header", True).option("inferSchema", True).csv(targets)


def spark_run_task(df, task_name, cleaned):
    from pyspark.sql import functions as F

    t0 = time.perf_counter()
    if task_name == TASK_COUNT:
        result_rows = df.count()
    elif cleaned:
        agg = df.groupBy("op_carrier", "year").agg(
            F.count("*").alias("total"),
            F.sum(F.when(F.col("cancelled") == 1, 1).otherwise(0)).alias("cancelled"),
            F.sum(F.when(F.col("is_delayed_15") == 1, 1).otherwise(0)).alias("delayed15"),
        )
        agg = agg.withColumn(
            "pct_delayed_15",
            F.round(F.col("delayed15") * 100.0 / (F.col("total") - F.col("cancelled")), 2),
        )
        result_rows = len(agg.collect())
    else:
        agg = df.groupBy(
            F.col("OP_CARRIER").alias("op_carrier"), F.year("FL_DATE").alias("year")
        ).agg(
            F.count("*").alias("total"),
            F.sum(F.when(F.col("CANCELLED") == 1, 1).otherwise(0)).alias("cancelled"),
            F.sum(
                F.when((F.col("CANCELLED") != 1) & (F.col("ARR_DELAY") >= 15), 1).otherwise(0)
            ).alias("delayed15"),
        )
        agg = agg.withColumn(
            "pct_delayed_15",
            F.round(F.col("delayed15") * 100.0 / (F.col("total") - F.col("cancelled")), 2),
        )
        result_rows = len(agg.collect())
    return result_rows, time.perf_counter() - t0


def scope_label(scope_years):
    return scope_years[0] if len(scope_years) == 1 else f"{scope_years[0]}-{scope_years[-1]}"


def add_row(rows, method, scope, task, elapsed, storage_gb, notes):
    rows.append(
        {
            "method": method,
            "dataset_scope": scope,
            "task_name": task,
            "elapsed_sec": round(elapsed, 2),
            "storage_gb": round(storage_gb, 3),
            "notes": notes,
        }
    )
    print(f"[BENCH] {method:<16} | {scope:<10} | {task:<27} | {elapsed:8.2f}s | {storage_gb:5.2f} GB")


def run_pandas_section(rows, pandas_year):
    import pandas as pd

    local_csv, stage_sec, size_bytes = download_raw_to_local(pandas_year)
    storage_gb = size_bytes / 1e9
    base_rss = current_rss_mb()
    try:
        for task in (TASK_COUNT, TASK_RATE):
            pandas_run_task(task, local_csv, pandas_year)  # warm-up: nạp page cache, bỏ số đo lần 1
            n_rows, elapsed, chunk_mb = pandas_run_task(task, local_csv, pandas_year)
            notes = (
                f"Pandas {pd.__version__}, usecols [FL_DATE, OP_CARRIER, ARR_DELAY, CANCELLED], "
                f"doc theo chunk {PANDAS_CHUNK_ROWS:,} dong (doc tron 1 luc bi OOM-kill tren VM 3.5 GB); "
                f"staging WebHDFS {pandas_year}.csv -> local {size_bytes / 1e6:.0f} MB mat {stage_sec:.1f}s "
                f"(khong tinh vao elapsed); elapsed la run thu 2 sau warm-up; df RAM moi chunk {chunk_mb:.0f} MB; "
                f"peak RSS tien trinh Python {peak_rss_mb():.0f} MB (truoc do {base_rss:.0f} MB); ket qua {n_rows:,}"
            )
            add_row(rows, "pandas_raw_csv", pandas_year, task, elapsed, storage_gb, notes)
    finally:
        if os.path.exists(local_csv):
            os.remove(local_csv)


def run_spark_scopes(rows, spark, scopes):
    exec_mem = spark.conf.get("spark.executor.memory", "default")
    exec_cores = spark.conf.get("spark.executor.cores", "default")
    for scope_years in scopes:
        label = scope_label(scope_years)
        for method, targets_fn, reader, cleaned in (
            ("spark_parquet", parquet_targets, spark_read_parquet, True),
            ("spark_raw_csv", raw_targets, spark_read_raw_csv, False),
        ):
            targets = targets_fn(scope_years)
            logical, physical = fs_summary(spark, targets)
            storage_gb = logical / 1e9
            # Gọi reader 1 lần cho mỗi (method, scope) để tránh lặp lại inferSchema=True nhiều lần trên CSV 7.1 GB.
            df = reader(spark, targets)
            for task in (TASK_COUNT, TASK_RATE):
                # Warm-up: chạy cùng tác vụ 1 lần để khởi động executor + nạp page cache,
                # lần đo chính thức là lần 2 nên không phụ thuộc thứ tự phương án.
                spark_run_task(df, task, cleaned)
                n_rows, elapsed = spark_run_task(df, task, cleaned)
                notes = (
                    f"Spark {spark.version}, 2 workers (executor {exec_mem}, {exec_cores} cores); "
                    f"{'Snappy Parquet phan vung' if cleaned else 'CSV tho, inferSchema=true'}; "
                    f"logical {logical / 1e6:.0f} MB, dia {physical / 1e9:.2f} GB do replication=2; "
                    f"elapsed la run thu 2 sau warm-up; ket qua {n_rows:,} dong"
                )
                add_row(rows, method, label, task, elapsed, storage_gb, notes)


def save_merged_csv(out_path, new_rows, merge_existing: bool):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    merged = {}
    if merge_existing and os.path.exists(out_path):
        with open(out_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["method"], row["dataset_scope"], row["task_name"])
                merged[key] = row
    for row in new_rows:
        key = (row["method"], row["dataset_scope"], row["task_name"])
        merged[key] = row
    final_rows = list(merged.values())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(final_rows)
    return final_rows


def main():
    parser = argparse.ArgumentParser(description="Benchmark Parquet vs CSV vs Pandas cho AFDA.")
    parser.add_argument("--pandas-year", default="2018", help="Năm dùng cho baseline Pandas (default: 2018).")
    parser.add_argument(
        "--part",
        choices=["all", "spark_full", "spark_year", "pandas_year"],
        default="all",
        help="Chạy toàn bộ hoặc từng phần (mặc định: all). Khi khác all sẽ gộp kết quả vào CSV hiện có.",
    )
    args = parser.parse_args()

    try:
        import pandas  # noqa: F401
    except ImportError:
        sys.exit("LỖI: image thiếu pandas. Chạy `docker compose up -d --build` trong spark/ rồi thử lại.")

    rows = []
    if args.part == "pandas_year":
        run_pandas_section(rows, args.pandas_year)
        final_rows = save_merged_csv(OUT_PATH, rows, merge_existing=True)
        print(f"\n[BENCH] Da cap nhat {len(rows)} dong (tong {len(final_rows)} dong) vao {OUT_PATH}")
        return

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName(f"04-benchmark-afda-{args.part}").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark_running = True
    try:
        years = list_clean_years(spark)
        if args.part == "spark_full":
            scopes = [years]
        elif args.part == "spark_year":
            if args.pandas_year not in years:
                sys.exit(f"LỖI: năm {args.pandas_year} chưa có trong {CLEAN_DIR}")
            scopes = [[args.pandas_year]]
        else:
            scopes = [years]
            if len(years) > 1 and args.pandas_year in years:
                scopes.append([args.pandas_year])

        print(f"[BENCH] Clean years tren HDFS: {', '.join(years)}")
        print(f"[BENCH] Scope so sanh ({args.part}): {', '.join(scope_label(s) for s in scopes)}")

        if args.part == "all":
            pandas_raw = fs_path(spark, f"{RAW_DIR}/{args.pandas_year}.csv")
            if not pandas_raw.getFileSystem(spark._jsc.hadoopConfiguration()).exists(pandas_raw):
                sys.exit(f"LỖI: {RAW_DIR}/{args.pandas_year}.csv không tồn tại trên HDFS để chạy baseline Pandas.")

        # Chạy Spark trước, dừng SparkSession để giải phóng executor JVM,
        # rồi mới chạy Pandas: trên laptop 8 GB (Docker VM ~3.5 GB) chạy song song sẽ OOM.
        run_spark_scopes(rows, spark, scopes)
        spark.stop()
        spark_running = False
        import gc

        gc.collect()

        if args.part == "all":
            run_pandas_section(rows, args.pandas_year)

        final_rows = save_merged_csv(OUT_PATH, rows, merge_existing=(args.part != "all"))
        print(f"\n[BENCH] Da ghi {len(rows)} dong moi (tong {len(final_rows)} dong) vao {OUT_PATH}")

        def elapsed_of(method, scope, task):
            for row in final_rows:
                if row["method"] == method and row["dataset_scope"] == scope and row["task_name"] == task:
                    val = float(row["elapsed_sec"])
                    return val if val > 0 else 0.001
            return None

        all_label = scope_label(years)
        pandas_label = args.pandas_year
        for task in (TASK_COUNT, TASK_RATE):
            pq = elapsed_of("spark_parquet", all_label, task)
            raw = elapsed_of("spark_raw_csv", all_label, task)
            pd_ = elapsed_of("pandas_raw_csv", pandas_label, task)
            if pq and raw:
                print(f"[SO SANH] {task}: Parquet nhanh hon CSV tho {raw / pq:.1f} lan (cung scope {all_label})")
            if pq and pd_:
                scope_note = "" if all_label == pandas_label else f" (Parquet scope {all_label}, Pandas {pandas_label})"
                print(f"[SO SANH] {task}: Pandas cham hon Spark Parquet {pd_ / pq:.1f} lan{scope_note}")
    finally:
        if spark_running:
            spark.stop()


if __name__ == "__main__":
    main()
