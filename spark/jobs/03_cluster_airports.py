"""Task 3 (MLlib): Phân cụm KMeans 380 sân bay theo lưu lượng và mức độ rủi ro trễ/hủy.

Chạy từ thư mục spark/:
  docker compose exec -T spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
    --conf spark.executor.memory=2g --conf spark.executor.cores=2 \
    --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=4 \
    /opt/spark/work-dir/jobs/03_cluster_airports.py
"""
import argparse
import csv
import json
import os
import time
from itertools import chain
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import SparkSession, functions as F

AIRPORT_STATS_DIR = "hdfs://namenode:9000/data/analytics/airport_stats"
HDFS_CLUSTERS_DIR = "hdfs://namenode:9000/data/analytics/airport_clusters"
HOST_CSV_PATH = "/opt/spark/work-dir/exports/analytics/airport_clusters.csv"
HOST_SUMMARY_PATH = "/opt/spark/work-dir/exports/models/kmeans_summary.json"

CLUSTER_LABELS = {
    3: ["Ổn định — Ít trễ", "Rủi ro trung bình", "Điểm nóng tắc nghẽn"],
    4: ["Ổn định — Ít trễ", "Rủi ro trung bình", "Rủi ro cao", "Điểm nóng tắc nghẽn"],
    5: ["Rất ổn định", "Ổn định", "Rủi ro trung bình", "Rủi ro cao", "Điểm nóng tắc nghẽn"],
}

FEATURE_COLS = [
    "log_flights",
    "pct_delayed_15",
    "pct_severe_event",
    "pct_cancelled",
    "avg_arr_delay",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Cluster airports using Spark MLlib KMeans.")
    parser.add_argument("--min-flights", type=int, default=1000)
    parser.add_argument("--k", default="auto", help="'auto' (best k in {3,4}) or '3', '4', '5'")
    return parser.parse_args()


def main():
    t0 = time.time()
    args = parse_args()

    spark = SparkSession.builder.appName("03-cluster-airports").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
        df = (
            spark.read.parquet(AIRPORT_STATS_DIR)
            .filter(
                (F.col("total_flights") >= args.min_flights)
                & F.col("pct_delayed_15").isNotNull()
                & F.col("pct_severe_event").isNotNull()
                & F.col("pct_cancelled").isNotNull()
                & F.col("avg_arr_delay").isNotNull()
            )
            .withColumn("log_flights", F.log1p(F.col("total_flights").cast("double")))
        )

        prep = Pipeline(
            stages=[
                VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features"),
                StandardScaler(inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True),
            ]
        )
        scaled_df = prep.fit(df).transform(df).cache()
        n_airports = scaled_df.count()
        print(f"[KMEANS] Airports with >= {args.min_flights:,} flights: {n_airports}", flush=True)

        evaluator = ClusteringEvaluator(
            featuresCol="scaled_features",
            predictionCol="raw_cluster",
            metricName="silhouette",
            distanceMeasure="squaredEuclidean",
        )

        models_by_k = {}
        silhouette_scores = {}
        for k_val in (3, 4, 5):
            km = KMeans(featuresCol="scaled_features", predictionCol="raw_cluster", k=k_val, seed=42, maxIter=50)
            model = km.fit(scaled_df)
            preds = model.transform(scaled_df)
            score = round(float(evaluator.evaluate(preds)), 4)
            models_by_k[k_val] = (model, preds)
            silhouette_scores[str(k_val)] = score
            print(f"[KMEANS] k={k_val} -> Silhouette={score}", flush=True)

        chosen_k = max((3, 4), key=lambda k_val: silhouette_scores[str(k_val)]) if args.k == "auto" else int(args.k)
        _, chosen_preds = models_by_k[chosen_k]
        print(f"[KMEANS] Chosen k={chosen_k} (Silhouette={silhouette_scores[str(chosen_k)]})", flush=True)

        # Sort raw clusters from lowest risk to highest risk for deterministic cluster_id and label
        risk_stats = (
            chosen_preds.groupBy("raw_cluster")
            .agg(
                F.count("*").alias("airport_count"),
                F.round(F.avg("total_flights"), 0).alias("avg_flights"),
                F.round(F.avg("pct_delayed_15"), 2).alias("avg_pct_delayed_15"),
                F.round(F.avg("pct_severe_event"), 2).alias("avg_pct_severe_event"),
                F.round(F.avg("pct_cancelled"), 2).alias("avg_pct_cancelled"),
                F.round(F.avg("avg_arr_delay"), 2).alias("avg_arr_delay"),
                (F.avg("pct_delayed_15") + F.lit(2.0) * F.avg("pct_severe_event")).alias("risk_index"),
            )
            .orderBy("risk_index")
            .collect()
        )

        labels_for_k = CLUSTER_LABELS[chosen_k]
        raw_to_id = {}
        raw_to_label = {}
        for idx, row in enumerate(risk_stats):
            rc = int(row["raw_cluster"])
            raw_to_id[rc] = idx
            raw_to_label[rc] = labels_for_k[idx]

        id_map = F.create_map([F.lit(x) for x in chain.from_iterable(raw_to_id.items())])
        label_map = F.create_map([F.lit(x) for x in chain.from_iterable(raw_to_label.items())])

        out_cols = [
            "origin",
            "airport_name",
            "city",
            "state",
            "latitude",
            "longitude",
            "total_flights",
            "pct_delayed_15",
            "pct_severe_event",
            "pct_cancelled",
            "avg_arr_delay",
            "cluster_id",
            "cluster_label",
        ]
        result_df = (
            chosen_preds.withColumn("cluster_id", id_map[F.col("raw_cluster")])
            .withColumn("cluster_label", label_map[F.col("raw_cluster")])
            .select(*out_cols)
            .orderBy(F.asc("cluster_id"), F.desc("total_flights"))
        )

        result_df.coalesce(1).write.mode("overwrite").parquet(HDFS_CLUSTERS_DIR)
        rows = result_df.collect()
        scaled_df.unpersist()

        os.makedirs(os.path.dirname(HOST_CSV_PATH), exist_ok=True)
        with open(HOST_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(out_cols)
            for r in rows:
                writer.writerow([r[c] for c in out_cols])

        clusters_summary = []
        for idx, row in enumerate(risk_stats):
            cid = idx
            clabel = labels_for_k[idx]
            reps = [
                {
                    "origin": r["origin"],
                    "city": r["city"],
                    "state": r["state"],
                    "total_flights": int(r["total_flights"]),
                    "pct_delayed_15": float(r["pct_delayed_15"]),
                    "pct_severe_event": float(r["pct_severe_event"]),
                }
                for r in rows
                if int(r["cluster_id"]) == cid
            ][:5]
            clusters_summary.append({
                "cluster_id": cid,
                "cluster_label": clabel,
                "airport_count": int(row["airport_count"]),
                "avg_flights": int(row["avg_flights"]),
                "avg_pct_delayed_15": float(row["avg_pct_delayed_15"]),
                "avg_pct_severe_event": float(row["avg_pct_severe_event"]),
                "avg_pct_cancelled": float(row["avg_pct_cancelled"]),
                "avg_arr_delay": float(row["avg_arr_delay"]),
                "top_airports": reps,
            })

        os.makedirs(os.path.dirname(HOST_SUMMARY_PATH), exist_ok=True)
        summary_payload = {
            "min_flights": args.min_flights,
            "airports_clustered": n_airports,
            "features": FEATURE_COLS,
            "silhouette_scores": silhouette_scores,
            "chosen_k": chosen_k,
            "clusters": clusters_summary,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        with open(HOST_SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, ensure_ascii=False)

        print(f"[KMEANS] Exported {len(rows)} airports -> {HOST_CSV_PATH} and {HOST_SUMMARY_PATH} in {summary_payload['elapsed_sec']}s")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
