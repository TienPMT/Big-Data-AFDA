"""Core MLlib (Block 4 — V2 Operational): Cảnh báo sớm trễ chuyến (>=15p) & sự cố nghiêm trọng (Hủy / >=60p).

Nâng cấp từ V1 (lịch bay tĩnh, 68 chiều) lên V2 Operational (84 chiều = pre-schedule mở rộng + 2–4h same-day lag):
  - Train: 2016–2017 (historical target-encoding tính trên 100% Train; fit model trên --train-sample-frac)
  - Test : 2018 (đánh giá trên --test-sample-frac dữ liệu năm 2018, giữ nguyên split V1 để đối chứng công bằng)
  - Anti-leakage: Toàn bộ đặc trưng vận hành cùng ngày chỉ dùng cửa sổ [t - 4h, t - 2h], dừng cứng 2 giờ trước giờ bay.
  - Hỗ trợ --mode prepare|train|all để tách bước build/cache vector lên HDFS, giúp mỗi lần train chỉ mất ~30–60s.

Chạy từ thư mục spark/:
  docker compose exec -T spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
    --conf spark.executor.memory=3g --conf spark.executor.cores=4 \
    --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16 \
    /opt/spark/work-dir/jobs/03_model.py --target delay15 --mode prepare --train-sample-frac 0.15 --test-sample-frac 0.35
"""
import argparse
import json
import math
import os
import time
from pyspark import StorageLevel
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession, functions as F

MODEL_VERSION = "v2_operational"
CLEAN_DIR = "hdfs://namenode:9000/data/clean/flights"
HDFS_MODELS_DIR = "hdfs://namenode:9000/data/models"
HDFS_CACHE_DIR = "hdfs://namenode:9000/data/models/_v2_cache"
HOST_MODELS_DIR = "/opt/spark/work-dir/exports/models"
METRICS_PATH = f"{HOST_MODELS_DIR}/metrics.json"
BUNDLE_PATH = f"{HOST_MODELS_DIR}/inference_bundle.json"

THRESHOLD_SWEEP_GRID = [0.40, 0.45, 0.50, 0.55, 0.60]

CAT_COLS = ["op_carrier", "month_str", "dow_str", "hour_str"]
NUMERIC_COLS = [
    # Original V1 (13)
    "distance",
    "crs_elapsed_time",
    "is_weekend",
    "month_sin",
    "month_cos",
    "hour_sin",
    "hour_cos",
    "origin_rate",
    "dest_rate",
    "carrier_rate",
    "route_rate",
    "hour_rate",
    "origin_hour_rate",
    # New V2 Pre-Schedule Enriched (9)
    "arr_hour_sin",
    "arr_hour_cos",
    "dest_hour_rate",
    "origin_month_rate",
    "dest_month_rate",
    "carrier_origin_rate",
    "carrier_hour_rate",
    "origin_sched_vol",
    "dest_sched_vol",
    # New V2 Operational Same-Day Lag 2–4h (7)
    "origin_lag_delay_rate_2_4h",
    "origin_lag_avg_dep_delay_2_4h",
    "origin_lag_cancel_rate_2_4h",
    "origin_lag_severe_rate_2_4h",
    "dest_lag_arr_delay_rate_2_4h",
    "carrier_lag_delay_rate_2_4h",
    "carrier_lag_cancel_rate_2_4h",
]

TARGET_CONFIG = {
    "delay15": {
        "label_col": "is_delayed_15",
        "description": "Arrival Delay >= 15 minutes (non-cancelled flights)",
    },
    "severe": {
        "label_col": "is_severe_event",
        "description": "Critical Event: Cancelled OR Arrival Delay >= 60 minutes",
    },
}


def meta_path_for(target: str) -> str:
    return f"{HOST_MODELS_DIR}/_v2_meta_{target}.json"


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate Spark MLlib V2 flight delay models.")
    parser.add_argument("--target", choices=["delay15", "severe", "both"], default="both")
    parser.add_argument("--mode", choices=["prepare", "train", "all"], default="all")
    parser.add_argument("--models", type=str, default="all", help="Comma-separated subset of lr,rf,gbt or 'all'")
    parser.add_argument("--train-sample-frac", type=float, default=0.15)
    parser.add_argument("--test-sample-frac", type=float, default=0.35)
    return parser.parse_args()


def parse_models_arg(raw: str) -> list[str]:
    """Parse --models into an ordered, deduplicated subset of ['lr', 'rf', 'gbt']."""
    cleaned = raw.strip().lower()
    if cleaned == "all":
        return ["lr", "rf", "gbt"]
    valid = {"lr", "rf", "gbt"}
    out = []
    for tok in cleaned.split(","):
        t = tok.strip()
        if not t:
            continue
        if t not in valid:
            raise ValueError(f"Unsupported model token '{t}'. Must be in {sorted(valid)} or 'all'.")
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError("--models must specify at least one of lr, rf, gbt, or 'all'.")
    return out


def load_json_if_exists(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def add_arr_hour(df: DataFrame) -> DataFrame:
    """Safely derive integer scheduled arrival hour [0..23] from crs_arr_time."""
    arr_hour_raw = F.floor(
        F.coalesce(F.col("crs_arr_time").cast("double"), F.col("crs_dep_time").cast("double"), F.lit(1200.0))
        / F.lit(100.0)
    ).cast("int")
    return df.withColumn(
        "arr_hour",
        F.when((arr_hour_raw >= 24) | (arr_hour_raw < 0), F.lit(0)).otherwise(arr_hour_raw),
    )


def compute_op_priors(base_train: DataFrame) -> dict[str, float]:
    """Compute operational baseline priors strictly on Train 2016–2017."""
    row = base_train.agg(
        F.avg(
            F.when(
                (F.col("cancelled") == 0) & F.col("dep_delay").isNotNull(),
                F.when(F.col("dep_delay") >= 15.0, 1.0).otherwise(0.0),
            )
        ).alias("dep_del15_prior"),
        F.avg(
            F.when(
                (F.col("cancelled") == 0) & F.col("dep_delay").isNotNull(),
                F.least(F.greatest(F.col("dep_delay").cast("double"), F.lit(-15.0)), F.lit(300.0)),
            )
        ).alias("avg_dep_delay"),
        F.avg(F.when(F.col("cancelled") == 1, 1.0).otherwise(0.0)).alias("cancel_prior"),
        F.avg(
            F.when((F.col("cancelled") == 1) | (F.col("dep_delay") >= 60.0), 1.0).otherwise(0.0)
        ).alias("dep_sev_prior"),
        F.avg(
            F.when(
                (F.col("cancelled") == 0) & F.col("arr_delay").isNotNull(),
                F.when(F.col("arr_delay") >= 15.0, 1.0).otherwise(0.0),
            )
        ).alias("arr_del15_prior"),
    ).collect()[0]

    return {
        "dep_del15_prior": float(row["dep_del15_prior"] or 0.17),
        "avg_dep_delay": float(row["avg_dep_delay"] or 9.0),
        "cancel_prior": float(row["cancel_prior"] or 0.015),
        "dep_sev_prior": float(row["dep_sev_prior"] or 0.07),
        "arr_del15_prior": float(row["arr_del15_prior"] or 0.18),
    }


def build_operational_tables(base_all: DataFrame, op_priors: dict[str, float]) -> tuple[dict[str, DataFrame], dict[str, float]]:
    """Build leak-free scheduled volume & 2–4h same-day operational lag tables via fast hourly hash aggs."""
    is_non_cancel_dep = (F.col("cancelled") == 0) & F.col("dep_delay").isNotNull()
    is_non_cancel_arr = (F.col("cancelled") == 0) & F.col("arr_delay").isNotNull()
    clipped_dep = F.least(F.greatest(F.col("dep_delay").cast("double"), F.lit(-15.0)), F.lit(300.0))

    # 1. Origin hourly aggregates (reused for both orig_sched & orig_lag)
    orig_hourly = base_all.groupBy("fl_date", "origin", "dep_hour").agg(
        F.count("*").cast("double").alias("n_sched"),
        F.sum(F.when(is_non_cancel_dep, 1.0).otherwise(0.0)).alias("n_dep_valid"),
        F.sum(F.when(is_non_cancel_dep & (F.col("dep_delay") >= 15.0), 1.0).otherwise(0.0)).alias("n_dep_del15"),
        F.sum(F.when(is_non_cancel_dep, clipped_dep).otherwise(0.0)).alias("sum_dep_delay"),
        F.sum(F.when(F.col("cancelled") == 1, 1.0).otherwise(0.0)).alias("n_cancel"),
        F.sum(
            F.when((F.col("cancelled") == 1) | (F.col("dep_delay") >= 60.0), 1.0).otherwise(0.0)
        ).alias("n_dep_sev"),
    )

    orig_sched = orig_hourly.select(
        "fl_date",
        "origin",
        "dep_hour",
        F.col("n_sched").alias("origin_sched_vol"),
    )

    m_orig = 5.0
    orig_lag = (
        orig_hourly.withColumn(
            "lag_target_hour",
            F.explode(F.array(F.col("dep_hour") + 2, F.col("dep_hour") + 3, F.col("dep_hour") + 4)),
        )
        .filter(F.col("lag_target_hour") <= 23)
        .groupBy("fl_date", "origin", F.col("lag_target_hour").alias("dep_hour"))
        .agg(
            F.sum("n_sched").alias("tot_sched"),
            F.sum("n_dep_valid").alias("tot_dep_valid"),
            F.sum("n_dep_del15").alias("tot_dep_del15"),
            F.sum("sum_dep_delay").alias("tot_sum_dep_delay"),
            F.sum("n_cancel").alias("tot_cancel"),
            F.sum("n_dep_sev").alias("tot_dep_sev"),
        )
        .select(
            "fl_date",
            "origin",
            "dep_hour",
            (
                (F.col("tot_dep_del15") + F.lit(m_orig * op_priors["dep_del15_prior"]))
                / (F.col("tot_dep_valid") + F.lit(m_orig))
            ).alias("origin_lag_delay_rate_2_4h"),
            (
                (F.col("tot_sum_dep_delay") + F.lit(m_orig * op_priors["avg_dep_delay"]))
                / (F.col("tot_dep_valid") + F.lit(m_orig))
            ).alias("origin_lag_avg_dep_delay_2_4h"),
            (
                (F.col("tot_cancel") + F.lit(m_orig * op_priors["cancel_prior"]))
                / (F.col("tot_sched") + F.lit(m_orig))
            ).alias("origin_lag_cancel_rate_2_4h"),
            (
                (F.col("tot_dep_sev") + F.lit(m_orig * op_priors["dep_sev_prior"]))
                / (F.col("tot_sched") + F.lit(m_orig))
            ).alias("origin_lag_severe_rate_2_4h"),
        )
    )

    # 2. Destination hourly aggregates (reused for dest_sched & dest_lag joined on target flight's dep_hour)
    dest_hourly = base_all.groupBy("fl_date", "dest", "arr_hour").agg(
        F.count("*").cast("double").alias("n_sched"),
        F.sum(F.when(is_non_cancel_arr, 1.0).otherwise(0.0)).alias("n_arr_valid"),
        F.sum(F.when(is_non_cancel_arr & (F.col("arr_delay") >= 15.0), 1.0).otherwise(0.0)).alias("n_arr_del15"),
    )

    dest_sched = dest_hourly.select(
        "fl_date",
        "dest",
        "arr_hour",
        F.col("n_sched").alias("dest_sched_vol"),
    )

    m_dest = 5.0
    dest_lag = (
        dest_hourly.withColumn(
            "lag_target_hour",
            F.explode(F.array(F.col("arr_hour") + 2, F.col("arr_hour") + 3, F.col("arr_hour") + 4)),
        )
        .filter(F.col("lag_target_hour") <= 23)
        .groupBy("fl_date", "dest", F.col("lag_target_hour").alias("dep_hour"))
        .agg(
            F.sum("n_arr_valid").alias("tot_arr_valid"),
            F.sum("n_arr_del15").alias("tot_arr_del15"),
        )
        .select(
            "fl_date",
            "dest",
            "dep_hour",
            (
                (F.col("tot_arr_del15") + F.lit(m_dest * op_priors["arr_del15_prior"]))
                / (F.col("tot_arr_valid") + F.lit(m_dest))
            ).alias("dest_lag_arr_delay_rate_2_4h"),
        )
    )

    # 3. Carrier-wide 2–4h lag
    m_car = 10.0
    carrier_lag = (
        base_all.groupBy("fl_date", "op_carrier", "dep_hour")
        .agg(
            F.count("*").cast("double").alias("n_sched"),
            F.sum(F.when(is_non_cancel_dep, 1.0).otherwise(0.0)).alias("n_dep_valid"),
            F.sum(F.when(is_non_cancel_dep & (F.col("dep_delay") >= 15.0), 1.0).otherwise(0.0)).alias("n_dep_del15"),
            F.sum(F.when(F.col("cancelled") == 1, 1.0).otherwise(0.0)).alias("n_cancel"),
        )
        .withColumn(
            "lag_target_hour",
            F.explode(F.array(F.col("dep_hour") + 2, F.col("dep_hour") + 3, F.col("dep_hour") + 4)),
        )
        .filter(F.col("lag_target_hour") <= 23)
        .groupBy("fl_date", "op_carrier", F.col("lag_target_hour").alias("dep_hour"))
        .agg(
            F.sum("n_sched").alias("tot_sched"),
            F.sum("n_dep_valid").alias("tot_dep_valid"),
            F.sum("n_dep_del15").alias("tot_dep_del15"),
            F.sum("n_cancel").alias("tot_cancel"),
        )
        .select(
            "fl_date",
            "op_carrier",
            "dep_hour",
            (
                (F.col("tot_dep_del15") + F.lit(m_car * op_priors["dep_del15_prior"]))
                / (F.col("tot_dep_valid") + F.lit(m_car))
            ).alias("carrier_lag_delay_rate_2_4h"),
            (
                (F.col("tot_cancel") + F.lit(m_car * op_priors["cancel_prior"]))
                / (F.col("tot_sched") + F.lit(m_car))
            ).alias("carrier_lag_cancel_rate_2_4h"),
        )
    )

    # Mean scheduled hourly flight volumes strictly on Train 2016–2017
    mean_orig_vol = float(
        orig_sched.filter(F.year("fl_date").isin(2016, 2017))
        .agg(F.avg("origin_sched_vol").alias("v"))
        .collect()[0]["v"]
        or 8.0
    )
    mean_dest_vol = float(
        dest_sched.filter(F.year("fl_date").isin(2016, 2017))
        .agg(F.avg("dest_sched_vol").alias("v"))
        .collect()[0]["v"]
        or 8.0
    )

    op_defaults = {
        "origin_sched_vol": round(mean_orig_vol, 2),
        "dest_sched_vol": round(mean_dest_vol, 2),
        "origin_lag_delay_rate_2_4h": round(op_priors["dep_del15_prior"], 6),
        "origin_lag_avg_dep_delay_2_4h": round(op_priors["avg_dep_delay"], 4),
        "origin_lag_cancel_rate_2_4h": round(op_priors["cancel_prior"], 6),
        "origin_lag_severe_rate_2_4h": round(op_priors["dep_sev_prior"], 6),
        "dest_lag_arr_delay_rate_2_4h": round(op_priors["arr_del15_prior"], 6),
        "carrier_lag_delay_rate_2_4h": round(op_priors["dep_del15_prior"], 6),
        "carrier_lag_cancel_rate_2_4h": round(op_priors["cancel_prior"], 6),
    }

    op_tables = {
        "orig_sched": orig_sched,
        "dest_sched": dest_sched,
        "orig_lag": orig_lag,
        "dest_lag": dest_lag,
        "carrier_lag": carrier_lag,
    }
    return op_tables, op_defaults


def compute_smoothed_rate_table(df: DataFrame, group_cols: list[str], out_col: str, prior: float, smoothing: float = 100.0) -> DataFrame:
    """Compute Laplace-smoothed historical positive rate exclusively on training data."""
    return df.groupBy(*group_cols).agg(
        ((F.sum("label") + F.lit(smoothing * prior)) / (F.count("*") + F.lit(smoothing))).alias(out_col)
    )


def build_base_features(df: DataFrame, label_col: str, mean_dist: float, mean_elapsed: float) -> DataFrame:
    """Project strictly pre-departure columns and cyclic time transforms (anti-leakage)."""
    pi2 = 2.0 * math.pi
    return (
        df.select(
            F.col(label_col).cast("double").alias("label"),
            F.col("fl_date"),
            F.col("op_carrier"),
            F.col("origin"),
            F.col("dest"),
            F.col("month").cast("int").alias("month"),
            F.col("day_of_week").cast("int").alias("day_of_week"),
            F.col("dep_hour").cast("int").alias("dep_hour"),
            F.col("arr_hour").cast("int").alias("arr_hour"),
            F.coalesce(F.col("distance").cast("double"), F.lit(mean_dist)).alias("distance"),
            F.coalesce(F.col("crs_elapsed_time").cast("double"), F.lit(mean_elapsed)).alias("crs_elapsed_time"),
        )
        .withColumn("month_str", F.col("month").cast("string"))
        .withColumn("dow_str", F.col("day_of_week").cast("string"))
        .withColumn("hour_str", F.col("dep_hour").cast("string"))
        .withColumn("is_weekend", F.when(F.col("day_of_week").isin(6, 7), F.lit(1.0)).otherwise(F.lit(0.0)))
        .withColumn("month_sin", F.sin(F.col("month") * F.lit(pi2 / 12.0)))
        .withColumn("month_cos", F.cos(F.col("month") * F.lit(pi2 / 12.0)))
        .withColumn("hour_sin", F.sin(F.col("dep_hour") * F.lit(pi2 / 24.0)))
        .withColumn("hour_cos", F.cos(F.col("dep_hour") * F.lit(pi2 / 24.0)))
        .withColumn("arr_hour_sin", F.sin(F.col("arr_hour") * F.lit(pi2 / 24.0)))
        .withColumn("arr_hour_cos", F.cos(F.col("arr_hour") * F.lit(pi2 / 24.0)))
    )


def join_rate_tables(df: DataFrame, rate_tables: dict[str, tuple[list[str], DataFrame]], prior: float) -> DataFrame:
    """Attach smoothed historical rate tables via LEFT Broadcast Join."""
    out = df
    for col_name, (keys, tbl) in rate_tables.items():
        out = out.join(F.broadcast(tbl), on=keys, how="left").withColumn(
            col_name, F.coalesce(F.col(col_name), F.lit(prior))
        )
    return out


def join_operational_tables(df: DataFrame, op_tables: dict[str, DataFrame], op_defaults: dict[str, float]) -> DataFrame:
    """Attach scheduled congestion volumes & 2–4h same-day operational lag tables, filling nulls with baseline priors."""
    out = (
        df.join(op_tables["orig_sched"], on=["fl_date", "origin", "dep_hour"], how="left")
        .join(op_tables["dest_sched"], on=["fl_date", "dest", "arr_hour"], how="left")
        .join(op_tables["orig_lag"], on=["fl_date", "origin", "dep_hour"], how="left")
        .join(op_tables["dest_lag"], on=["fl_date", "dest", "dep_hour"], how="left")
        .join(op_tables["carrier_lag"], on=["fl_date", "op_carrier", "dep_hour"], how="left")
    )
    fill_map = {
        "origin_sched_vol": 1.0,
        "dest_sched_vol": 1.0,
        "origin_lag_delay_rate_2_4h": op_defaults["origin_lag_delay_rate_2_4h"],
        "origin_lag_avg_dep_delay_2_4h": op_defaults["origin_lag_avg_dep_delay_2_4h"],
        "origin_lag_cancel_rate_2_4h": op_defaults["origin_lag_cancel_rate_2_4h"],
        "origin_lag_severe_rate_2_4h": op_defaults["origin_lag_severe_rate_2_4h"],
        "dest_lag_arr_delay_rate_2_4h": op_defaults["dest_lag_arr_delay_rate_2_4h"],
        "carrier_lag_delay_rate_2_4h": op_defaults["carrier_lag_delay_rate_2_4h"],
        "carrier_lag_cancel_rate_2_4h": op_defaults["carrier_lag_cancel_rate_2_4h"],
    }
    for col_name, default_val in fill_map.items():
        out = out.withColumn(col_name, F.coalesce(F.col(col_name), F.lit(float(default_val))))
    return out


def extract_rate_dict(tbl: DataFrame, keys: list[str], val_col: str) -> dict:
    """Collect a compact rate table to a JSON-serializable lookup dict."""
    rows = tbl.collect()
    if len(keys) == 1:
        k = keys[0]
        return {str(r[k]): round(float(r[val_col]), 6) for r in rows}
    return {f"{r[keys[0]]}-{r[keys[1]]}": round(float(r[val_col]), 6) for r in rows}


def _compute_cls_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    total = max(tp + fp + tn + fn, 1)
    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_predictions(preds: DataFrame) -> dict:
    """Compute ROC-AUC, PR-AUC, Confusion Matrix (@0.50), and single-pass threshold sweep."""
    scored = preds.select(
        F.col("label"),
        F.col("rawPrediction"),
        F.col("prediction"),
        vector_to_array("probability")[1].alias("p1"),
    ).persist(StorageLevel.MEMORY_AND_DISK)

    try:
        eval_roc = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC", numBins=200
        )
        eval_pr = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR", numBins=200
        )

        roc_auc = float(eval_roc.evaluate(scored))
        pr_auc = float(eval_pr.evaluate(scored))

        agg_exprs = [
            F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("tp"),
            F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("fp"),
            F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("tn"),
            F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("fn"),
        ]
        for th in THRESHOLD_SWEEP_GRID:
            tag = f"{int(round(th * 100)):02d}"
            pred_th = F.col("p1") >= F.lit(th)
            agg_exprs.extend([
                F.sum(F.when((F.col("label") == 1.0) & pred_th, 1).otherwise(0)).alias(f"tp_{tag}"),
                F.sum(F.when((F.col("label") == 0.0) & pred_th, 1).otherwise(0)).alias(f"fp_{tag}"),
                F.sum(F.when((F.col("label") == 0.0) & (~pred_th), 1).otherwise(0)).alias(f"tn_{tag}"),
                F.sum(F.when((F.col("label") == 1.0) & (~pred_th), 1).otherwise(0)).alias(f"fn_{tag}"),
            ])

        cm = scored.agg(*agg_exprs).collect()[0]
    finally:
        scored.unpersist()

    tp, fp, tn, fn = int(cm["tp"]), int(cm["fp"]), int(cm["tn"]), int(cm["fn"])
    base_cls = _compute_cls_metrics(tp, fp, tn, fn)

    threshold_sweep = []
    for th in THRESHOLD_SWEEP_GRID:
        tag = f"{int(round(th * 100)):02d}"
        th_cls = _compute_cls_metrics(
            int(cm[f"tp_{tag}"]),
            int(cm[f"fp_{tag}"]),
            int(cm[f"tn_{tag}"]),
            int(cm[f"fn_{tag}"]),
        )
        threshold_sweep.append({"threshold": th, **th_cls})

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        **base_cls,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "threshold_sweep": threshold_sweep,
    }


def build_feature_names(prep_model) -> tuple[list[str], dict[str, list[str]]]:
    """Reconstruct exact VectorAssembler feature order from fitted StringIndexer + OHE stages."""
    indexer_labels = {}
    feature_names = []
    for idx, col_name in enumerate(CAT_COLS):
        labels = list(prep_model.stages[idx].labels)
        indexer_labels[col_name] = labels
        for lbl in labels:
            feature_names.append(f"{col_name}={lbl}")
    feature_names.extend(NUMERIC_COLS)
    return feature_names, indexer_labels


def extract_top_features(model, feature_names: list[str], top_n: int = 15) -> list[dict]:
    """Extract sorted top-N feature importances from tree-based Spark ML models."""
    importances = model.featureImportances.toArray().tolist()
    return sorted(
        [{"feature": name, "importance": round(float(imp), 5)} for name, imp in zip(feature_names, importances)],
        key=lambda x: x["importance"],
        reverse=True,
    )[:top_n]


def prepare_target(
    spark: SparkSession,
    target: str,
    train_sample_frac: float,
    test_sample_frac: float,
) -> dict:
    """Materialize feature-engineered train/test vectors + PipelineModel onto HDFS _v2_cache."""
    t0 = time.time()
    cfg = TARGET_CONFIG[target]
    label_col = cfg["label_col"]
    print(f"\n==================== PREPARE FEATURES ({MODEL_VERSION}): {target} ({label_col}) ====================", flush=True)

    needed_cols = [
        "fl_date", "year", "month", "day_of_week", "op_carrier", "origin", "dest",
        "crs_dep_time", "dep_hour", "crs_arr_time", "dep_delay", "arr_delay",
        "cancelled", "crs_elapsed_time", "distance", label_col,
    ]
    base_all = add_arr_hour(
        spark.read.parquet(CLEAN_DIR)
        .filter(F.col("year").isin(2016, 2017, 2018) & F.col("dep_hour").between(0, 23))
        .select(*needed_cols)
    )

    op_priors = compute_op_priors(base_all.filter(F.col("year").isin(2016, 2017)))
    op_tables, op_defaults = build_operational_tables(base_all, op_priors)

    labeled = base_all.filter(F.col(label_col).isNotNull())
    raw_train_full = labeled.filter(F.col("year").isin(2016, 2017))
    raw_test_full = labeled.filter(F.col("year") == 2018)
    if test_sample_frac < 1.0:
        raw_test_full = raw_test_full.sample(False, test_sample_frac, seed=42)

    stats = raw_train_full.agg(
        F.count("*").alias("n_train"),
        F.avg(F.col(label_col).cast("double")).alias("prior"),
        F.avg(F.col("distance").cast("double")).alias("mean_dist"),
        F.avg(F.col("crs_elapsed_time").cast("double")).alias("mean_elapsed"),
    ).collect()[0]

    n_train_full = int(stats["n_train"])
    prior = float(stats["prior"])
    mean_dist = float(stats["mean_dist"])
    mean_elapsed = float(stats["mean_elapsed"])
    print(f"[{target}] Full Train 2016-2017 rows: {n_train_full:,} | positive_rate={prior:.4f}", flush=True)

    train_full_feat = build_base_features(raw_train_full, label_col, mean_dist, mean_elapsed)
    test_feat = build_base_features(raw_test_full, label_col, mean_dist, mean_elapsed)

    rate_specs = [
        ("origin_rate", ["origin"]),
        ("dest_rate", ["dest"]),
        ("carrier_rate", ["op_carrier"]),
        ("route_rate", ["origin", "dest"]),
        ("hour_rate", ["dep_hour"]),
        ("origin_hour_rate", ["origin", "dep_hour"]),
        ("dest_hour_rate", ["dest", "arr_hour"]),
        ("origin_month_rate", ["origin", "month"]),
        ("dest_month_rate", ["dest", "month"]),
        ("carrier_origin_rate", ["op_carrier", "origin"]),
        ("carrier_hour_rate", ["op_carrier", "dep_hour"]),
    ]
    rate_tables = {
        out_col: (keys, compute_smoothed_rate_table(train_full_feat, keys, out_col, prior, smoothing=100.0))
        for out_col, keys in rate_specs
    }

    train_sampled = train_full_feat
    if train_sample_frac < 1.0:
        train_sampled = train_full_feat.sample(False, train_sample_frac, seed=42)

    train_joined = join_operational_tables(join_rate_tables(train_sampled, rate_tables, prior), op_tables, op_defaults)
    test_joined = join_operational_tables(join_rate_tables(test_feat, rate_tables, prior), op_tables, op_defaults)

    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in CAT_COLS
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in CAT_COLS],
        outputCols=[f"{c}_vec" for c in CAT_COLS],
        dropLast=True,
        handleInvalid="error",
    )
    assembler = VectorAssembler(
        inputCols=[f"{c}_vec" for c in CAT_COLS] + NUMERIC_COLS,
        outputCol="features",
        handleInvalid="keep",
    )
    cat_model = Pipeline(stages=indexers + [encoder]).fit(train_sampled.select(*CAT_COLS))
    prep_model = PipelineModel(stages=list(cat_model.stages) + [assembler])
    feature_names, indexer_labels = build_feature_names(prep_model)

    cache_root = f"{HDFS_CACHE_DIR}/{target}"
    prep_model.write().overwrite().save(f"{cache_root}/prep_model")

    train_vec_path = f"{cache_root}/train_vec"
    test_vec_path = f"{cache_root}/test_vec"
    prep_model.transform(train_joined).select("label", "features").write.mode("overwrite").parquet(train_vec_path)
    prep_model.transform(test_joined).select("label", "features").write.mode("overwrite").parquet(test_vec_path)

    cnt_row = (
        spark.read.parquet(train_vec_path)
        .agg(
            F.count("*").alias("n"),
            F.sum(F.when(F.col("label") == 1.0, 1).otherwise(0)).alias("pos"),
        )
        .collect()[0]
    )
    n_sampled = int(cnt_row["n"])
    pos_cnt = int(cnt_row["pos"])
    pos_rate_sampled = pos_cnt / max(n_sampled, 1)
    w_pos = 0.5 / max(pos_rate_sampled, 1e-6)
    w_neg = 0.5 / max(1.0 - pos_rate_sampled, 1e-6)

    lookups = {
        out_col: extract_rate_dict(tbl, keys, out_col)
        for out_col, (keys, tbl) in rate_tables.items()
    }

    meta = {
        "model_version": MODEL_VERSION,
        "target": target,
        "feature_dim": len(feature_names),
        "n_train_full": n_train_full,
        "n_sampled": n_sampled,
        "prior": round(prior, 6),
        "mean_dist": round(mean_dist, 2),
        "mean_elapsed": round(mean_elapsed, 2),
        "w_pos": round(w_pos, 6),
        "w_neg": round(w_neg, 6),
        "op_defaults": op_defaults,
        "feature_names": feature_names,
        "indexer_labels": indexer_labels,
        "lookups": lookups,
        "prepare_sec": round(time.time() - t0, 2),
    }
    save_json(meta_path_for(target), meta)
    print(
        f"[{target}] Prepared cache -> train_rows={n_sampled:,}, dim={len(feature_names)}, "
        f"w_pos={w_pos:.2f}, w_neg={w_neg:.2f} in {meta['prepare_sec']}s",
        flush=True,
    )
    return meta


def train_target(
    spark: SparkSession,
    target: str,
    selected_models: list[str],
    meta: dict | None = None,
) -> None:
    """Load cached train_vec/test_vec from HDFS, fit/eval selected models, and export artifacts."""
    t0 = time.time()
    cfg = TARGET_CONFIG[target]
    label_col = cfg["label_col"]
    if meta is None:
        m_path = meta_path_for(target)
        if not os.path.exists(m_path):
            raise FileNotFoundError(f"Missing {m_path}. Run --target {target} --mode prepare first.")
        meta = load_json_if_exists(m_path)

    feature_names = meta["feature_names"]
    n_train_full = int(meta["n_train_full"])
    n_sampled = int(meta["n_sampled"])
    prior = float(meta["prior"])
    mean_dist = float(meta["mean_dist"])
    mean_elapsed = float(meta["mean_elapsed"])
    w_pos = float(meta["w_pos"])
    w_neg = float(meta["w_neg"])
    op_defaults = meta["op_defaults"]
    indexer_labels = meta["indexer_labels"]
    lookups = meta["lookups"]

    print(
        f"\n==================== TRAINING TARGET ({MODEL_VERSION}): {target} ({label_col}) | models={selected_models} ====================",
        flush=True,
    )

    cache_root = f"{HDFS_CACHE_DIR}/{target}"
    prep_model = PipelineModel.load(f"{cache_root}/prep_model")
    train_ready = (
        spark.read.parquet(f"{cache_root}/train_vec")
        .withColumn(
            "class_weight",
            F.when(F.col("label") == 1.0, F.lit(w_pos)).otherwise(F.lit(w_neg)),
        )
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    train_ready.count()
    test_vec = spark.read.parquet(f"{cache_root}/test_vec")

    print(f"[{target}] Loaded cached vectors | train={n_sampled:,}, dim={len(feature_names)}", flush=True)

    run_metrics: dict[str, dict] = {}
    fitted_models: dict[str, object] = {}
    gbt_feat_imp = None
    rf_feat_imp = None

    try:
        # 1. Logistic Regression
        if "lr" in selected_models:
            t_lr = time.time()
            print(f"[{target}] Fitting LogisticRegression (maxIter=30, regParam=0.01)...", flush=True)
            lr = LogisticRegression(
                featuresCol="features",
                labelCol="label",
                weightCol="class_weight",
                maxIter=30,
                regParam=0.01,
            )
            lr_model = lr.fit(train_ready)
            assert len(feature_names) == lr_model.numFeatures, (
                f"Feature name count {len(feature_names)} != LR numFeatures {lr_model.numFeatures}"
            )
            lr_metrics = evaluate_predictions(lr_model.transform(test_vec))
            lr_metrics["train_eval_sec"] = round(time.time() - t_lr, 2)
            run_metrics["logistic_regression"] = lr_metrics
            fitted_models["logistic_regression"] = lr_model
            print(
                f"[{target}] LogisticRegression -> ROC-AUC={lr_metrics['roc_auc']}, PR-AUC={lr_metrics['pr_auc']}, "
                f"F1={lr_metrics['f1']}, Recall={lr_metrics['recall']}, Precision={lr_metrics['precision']} ({lr_metrics['train_eval_sec']}s)",
                flush=True,
            )

        # 2. Random Forest
        if "rf" in selected_models:
            t_rf = time.time()
            print(f"[{target}] Fitting RandomForestClassifier (numTrees=30, maxDepth=7)...", flush=True)
            rf = RandomForestClassifier(
                featuresCol="features",
                labelCol="label",
                weightCol="class_weight",
                numTrees=30,
                maxDepth=7,
                subsamplingRate=0.8,
                featureSubsetStrategy="sqrt",
                maxBins=32,
                seed=42,
            )
            rf_model = rf.fit(train_ready)
            rf_metrics = evaluate_predictions(rf_model.transform(test_vec))
            rf_metrics["train_eval_sec"] = round(time.time() - t_rf, 2)
            run_metrics["random_forest"] = rf_metrics
            fitted_models["random_forest"] = rf_model
            rf_feat_imp = extract_top_features(rf_model, feature_names)
            print(
                f"[{target}] RandomForest       -> ROC-AUC={rf_metrics['roc_auc']}, PR-AUC={rf_metrics['pr_auc']}, "
                f"F1={rf_metrics['f1']}, Recall={rf_metrics['recall']}, Precision={rf_metrics['precision']} ({rf_metrics['train_eval_sec']}s)",
                flush=True,
            )

        # 3. GBTClassifier
        if "gbt" in selected_models:
            t_gbt = time.time()
            print(f"[{target}] Fitting GBTClassifier (maxDepth=5, maxIter=20, stepSize=0.1)...", flush=True)
            gbt = GBTClassifier(
                featuresCol="features",
                labelCol="label",
                weightCol="class_weight",
                maxDepth=5,
                maxIter=20,
                stepSize=0.1,
                subsamplingRate=0.8,
                maxBins=32,
                seed=42,
            )
            gbt_model = gbt.fit(train_ready)
            gbt_metrics = evaluate_predictions(gbt_model.transform(test_vec))
            gbt_metrics["train_eval_sec"] = round(time.time() - t_gbt, 2)
            run_metrics["gbt"] = gbt_metrics
            fitted_models["gbt"] = gbt_model
            gbt_feat_imp = extract_top_features(gbt_model, feature_names)
            print(
                f"[{target}] GBTClassifier      -> ROC-AUC={gbt_metrics['roc_auc']}, PR-AUC={gbt_metrics['pr_auc']}, "
                f"F1={gbt_metrics['f1']}, Recall={gbt_metrics['recall']}, Precision={gbt_metrics['precision']} ({gbt_metrics['train_eval_sec']}s)",
                flush=True,
            )
    finally:
        train_ready.unpersist()

    n_test = sum(next(iter(run_metrics.values()))["confusion_matrix"].values())
    print(f"[{target}] Test 2018 rows: {n_test:,}", flush=True)

    # Merge metrics safely if same train/test split AND same model_version
    metrics_all = load_json_if_exists(METRICS_PATH)
    prev_entry = metrics_all.get(target, {})
    same_split = (
        prev_entry.get("model_version") == MODEL_VERSION
        and prev_entry.get("train_sampled_rows") == n_sampled
        and prev_entry.get("test_rows") == n_test
    )
    if same_split:
        merged_models = dict(prev_entry.get("models", {}))
        merged_models.update(run_metrics)
        if gbt_feat_imp is None:
            gbt_feat_imp = prev_entry.get("gbt_top_features")
        if rf_feat_imp is None:
            rf_feat_imp = prev_entry.get("rf_top_features")
    else:
        merged_models = dict(run_metrics)

    best_name = max(merged_models.keys(), key=lambda k: merged_models[k]["roc_auc"])
    hdfs_model_path = f"{HDFS_MODELS_DIR}/{target}_best"
    if best_name in fitted_models:
        best_pipeline_model = PipelineModel(stages=list(prep_model.stages) + [fitted_models[best_name]])
        best_pipeline_model.write().overwrite().save(hdfs_model_path)
        print(f"[{target}] Saved best model ({best_name}, ROC-AUC={merged_models[best_name]['roc_auc']}) -> {hdfs_model_path}", flush=True)
    else:
        print(
            f"[{target}] Existing HDFS best model ({best_name}, ROC-AUC={merged_models[best_name]['roc_auc']}) "
            f"retains higher ROC-AUC and is preserved at {hdfs_model_path}",
            flush=True,
        )

    target_payload = {
        "model_version": MODEL_VERSION,
        "feature_dim": len(feature_names),
        "description": cfg["description"],
        "label_col": label_col,
        "train_years": [2016, 2017],
        "test_year": 2018,
        "train_full_rows": n_train_full,
        "train_sampled_rows": n_sampled,
        "test_rows": n_test,
        "train_positive_rate": round(prior, 4),
        "op_defaults": op_defaults,
        "best_model": best_name,
        "models": merged_models,
        "total_sec": round(time.time() - t0, 2),
    }
    if gbt_feat_imp is not None:
        target_payload["gbt_top_features"] = gbt_feat_imp
    if rf_feat_imp is not None:
        target_payload["rf_top_features"] = rf_feat_imp
    metrics_all[target] = target_payload
    save_json(METRICS_PATH, metrics_all)

    # Update lightweight inference_bundle.json for sub-5ms Streamlit live demo
    bundle_all = load_json_if_exists(BUNDLE_PATH)
    if "logistic_regression" in fitted_models:
        lr_fitted = fitted_models["logistic_regression"]
        bundle_entry = {
            "model_version": MODEL_VERSION,
            "feature_dim": len(feature_names),
            "description": cfg["description"],
            "global_prior": round(prior, 6),
            "mean_distance": round(mean_dist, 2),
            "mean_elapsed_time": round(mean_elapsed, 2),
            "op_defaults": op_defaults,
            "cat_cols": CAT_COLS,
            "numeric_cols": NUMERIC_COLS,
            "indexer_labels": indexer_labels,
            "lr_intercept": round(float(lr_fitted.intercept), 8),
            "lr_coefficients": [round(float(c), 8) for c in lr_fitted.coefficients.toArray().tolist()],
            "lookups": lookups,
        }
        if gbt_feat_imp is not None:
            bundle_entry["gbt_top_features"] = gbt_feat_imp
        if rf_feat_imp is not None:
            bundle_entry["rf_top_features"] = rf_feat_imp
        bundle_all[target] = bundle_entry
    elif target in bundle_all and bundle_all[target].get("model_version") == MODEL_VERSION:
        if gbt_feat_imp is not None:
            bundle_all[target]["gbt_top_features"] = gbt_feat_imp
        if rf_feat_imp is not None:
            bundle_all[target]["rf_top_features"] = rf_feat_imp
    save_json(BUNDLE_PATH, bundle_all)
    print(f"[{target}] Updated {METRICS_PATH} and {BUNDLE_PATH} in {round(time.time() - t0, 2)}s", flush=True)


def main():
    args = parse_args()
    selected_models = parse_models_arg(args.models) if args.mode != "prepare" else []
    spark = SparkSession.builder.appName(f"03-model-v2-{args.target}-{args.mode}-{args.models}").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        targets = ["delay15", "severe"] if args.target == "both" else [args.target]
        for t in targets:
            if args.mode == "prepare":
                prepare_target(spark, t, args.train_sample_frac, args.test_sample_frac)
            elif args.mode == "train":
                train_target(spark, t, selected_models)
            else:
                meta = prepare_target(spark, t, args.train_sample_frac, args.test_sample_frac)
                train_target(spark, t, selected_models, meta=meta)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
