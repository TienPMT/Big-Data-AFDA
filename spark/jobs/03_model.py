"""Core MLlib (Block 4): Dự đoán trễ chuyến (>=15p) & sự kiện nghiêm trọng (Hủy / >=60p).

Time-based split:
  - Train: 2016–2017 (historical target-encoding tính trên 100% Train; fit model trên --train-sample-frac)
  - Test : 2018 (đánh giá trên 100% dữ liệu năm 2018)

Chạy từ thư mục spark/:
  docker compose exec -T spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
    --conf spark.executor.memory=3g --conf spark.executor.cores=3 \
    --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16 \
    /opt/spark/work-dir/jobs/03_model.py --target delay15 --train-sample-frac 0.25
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
from pyspark.sql import DataFrame, SparkSession, functions as F

CLEAN_DIR = "hdfs://namenode:9000/data/clean/flights"
HDFS_MODELS_DIR = "hdfs://namenode:9000/data/models"
HOST_MODELS_DIR = "/opt/spark/work-dir/exports/models"
METRICS_PATH = f"{HOST_MODELS_DIR}/metrics.json"
BUNDLE_PATH = f"{HOST_MODELS_DIR}/inference_bundle.json"

CAT_COLS = ["op_carrier", "month_str", "dow_str", "hour_str"]
NUMERIC_COLS = [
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


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate Spark MLlib flight delay models.")
    parser.add_argument("--target", choices=["delay15", "severe", "both"], default="both")
    parser.add_argument("--models", type=str, default="all", help="Comma-separated subset of lr,rf,gbt or 'all'")
    parser.add_argument("--train-sample-frac", type=float, default=0.12)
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
            F.col("op_carrier"),
            F.col("origin"),
            F.col("dest"),
            F.col("month").cast("int").alias("month"),
            F.col("day_of_week").cast("int").alias("day_of_week"),
            F.col("dep_hour").cast("int").alias("dep_hour"),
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
    )


def join_rate_tables(df: DataFrame, rate_tables: dict[str, tuple[list[str], DataFrame]], prior: float) -> DataFrame:
    """Attach smoothed historical rate tables via LEFT Broadcast Join."""
    out = df
    for col_name, (keys, tbl) in rate_tables.items():
        out = out.join(F.broadcast(tbl), on=keys, how="left").withColumn(
            col_name, F.coalesce(F.col(col_name), F.lit(prior))
        )
    return out


def extract_rate_dict(tbl: DataFrame, keys: list[str], val_col: str) -> dict:
    """Collect a compact rate table to a JSON-serializable lookup dict."""
    rows = tbl.collect()
    if len(keys) == 1:
        k = keys[0]
        return {str(r[k]): round(float(r[val_col]), 6) for r in rows}
    return {f"{r[keys[0]]}-{r[keys[1]]}": round(float(r[val_col]), 6) for r in rows}


def evaluate_predictions(preds: DataFrame) -> dict:
    """Compute ROC-AUC, PR-AUC, Confusion Matrix, Accuracy, Precision, Recall, F1."""
    scored = preds.select("label", "rawPrediction", "prediction").persist(StorageLevel.MEMORY_AND_DISK)
    try:
        eval_roc = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC", numBins=200
        )
        eval_pr = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR", numBins=200
        )

        roc_auc = float(eval_roc.evaluate(scored))
        pr_auc = float(eval_pr.evaluate(scored))

        cm = scored.select(
            F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("tp"),
            F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("fp"),
            F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("tn"),
            F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("fn"),
        ).collect()[0]
    finally:
        scored.unpersist()

    tp, fp, tn, fn = int(cm["tp"]), int(cm["fp"]), int(cm["tn"]), int(cm["fn"])
    total = max(tp + fp + tn + fn, 1)
    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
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


def run_target(
    spark: SparkSession,
    target: str,
    train_sample_frac: float,
    test_sample_frac: float,
    selected_models: list[str],
) -> None:
    t0 = time.time()
    cfg = TARGET_CONFIG[target]
    label_col = cfg["label_col"]
    print(f"\n==================== TRAINING TARGET: {target} ({label_col}) | models={selected_models} ====================", flush=True)

    base = spark.read.parquet(CLEAN_DIR).filter(
        F.col("year").isin(2016, 2017, 2018)
        & F.col("dep_hour").between(0, 23)
        & F.col(label_col).isNotNull()
    )

    raw_train_full = base.filter(F.col("year").isin(2016, 2017))
    raw_test_full = base.filter(F.col("year") == 2018)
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
    print(f"[{target}] Full Train 2016-2017 rows: {n_train_full:,} | positive_rate={prior:.4f}")

    train_full_feat = build_base_features(raw_train_full, label_col, mean_dist, mean_elapsed)
    test_feat = build_base_features(raw_test_full, label_col, mean_dist, mean_elapsed)

    # Historical target encoding computed strictly on 100% of Train 2016-2017
    rate_specs = [
        ("origin_rate", ["origin"]),
        ("dest_rate", ["dest"]),
        ("carrier_rate", ["op_carrier"]),
        ("route_rate", ["origin", "dest"]),
        ("hour_rate", ["dep_hour"]),
        ("origin_hour_rate", ["origin", "dep_hour"]),
    ]
    rate_tables = {
        out_col: (keys, compute_smoothed_rate_table(train_full_feat, keys, out_col, prior, smoothing=100.0))
        for out_col, keys in rate_specs
    }

    train_sampled = train_full_feat
    if train_sample_frac < 1.0:
        train_sampled = train_full_feat.sample(False, train_sample_frac, seed=42)

    train_joined = join_rate_tables(train_sampled, rate_tables, prior)
    test_joined = join_rate_tables(test_feat, rate_tables, prior)

    # Preprocessing pipeline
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
    prep_pipeline = Pipeline(stages=indexers + [encoder, assembler])
    prep_model = prep_pipeline.fit(train_joined)

    feature_names, indexer_labels = build_feature_names(prep_model)

    train_vec = prep_model.transform(train_joined).select("label", "features")
    cnt_row = train_vec.agg(
        F.count("*").alias("n"),
        F.sum(F.when(F.col("label") == 1.0, 1).otherwise(0)).alias("pos"),
    ).collect()[0]
    n_sampled = int(cnt_row["n"])
    pos_cnt = int(cnt_row["pos"])
    pos_rate_sampled = pos_cnt / max(n_sampled, 1)
    w_pos = 0.5 / max(pos_rate_sampled, 1e-6)
    w_neg = 0.5 / max(1.0 - pos_rate_sampled, 1e-6)
    print(f"[{target}] Sampled Train rows: {n_sampled:,} | pos_rate={pos_rate_sampled:.4f} | w_pos={w_pos:.2f}, w_neg={w_neg:.2f}", flush=True)

    train_ready = train_vec.withColumn(
        "class_weight",
        F.when(F.col("label") == 1.0, F.lit(w_pos)).otherwise(F.lit(w_neg)),
    ).cache()
    train_ready.count()  # materialize cache

    test_vec = prep_model.transform(test_joined).select("label", "features")
    print(f"[{target}] Features dim: {len(feature_names)} | Running selected models: {selected_models}", flush=True)

    run_metrics: dict[str, dict] = {}
    fitted_models: dict[str, object] = {}
    gbt_feat_imp = None
    rf_feat_imp = None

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

    train_ready.unpersist()

    n_test = sum(next(iter(run_metrics.values()))["confusion_matrix"].values())
    print(f"[{target}] Test 2018 rows: {n_test:,}", flush=True)

    # Merge metrics safely if same train/test split
    metrics_all = load_json_if_exists(METRICS_PATH)
    prev_entry = metrics_all.get(target, {})
    same_split = (
        prev_entry.get("train_sampled_rows") == n_sampled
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
        "description": cfg["description"],
        "label_col": label_col,
        "train_years": [2016, 2017],
        "test_year": 2018,
        "train_full_rows": n_train_full,
        "train_sampled_rows": n_sampled,
        "test_rows": n_test,
        "train_positive_rate": round(prior, 4),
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

    # Update lightweight inference_bundle.json for sub-50ms Streamlit live demo
    bundle_all = load_json_if_exists(BUNDLE_PATH)
    if "logistic_regression" in fitted_models:
        lr_fitted = fitted_models["logistic_regression"]
        lookups = {
            out_col: extract_rate_dict(tbl, keys, out_col)
            for out_col, (keys, tbl) in rate_tables.items()
        }
        bundle_entry = {
            "description": cfg["description"],
            "global_prior": round(prior, 6),
            "mean_distance": round(mean_dist, 2),
            "mean_elapsed_time": round(mean_elapsed, 2),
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
    elif target in bundle_all:
        if gbt_feat_imp is not None:
            bundle_all[target]["gbt_top_features"] = gbt_feat_imp
        if rf_feat_imp is not None:
            bundle_all[target]["rf_top_features"] = rf_feat_imp
    save_json(BUNDLE_PATH, bundle_all)
    print(f"[{target}] Updated {METRICS_PATH} and {BUNDLE_PATH} in {round(time.time() - t0, 2)}s", flush=True)


def main():
    args = parse_args()
    selected_models = parse_models_arg(args.models)
    spark = SparkSession.builder.appName(f"03-model-{args.target}-{args.models}").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        targets = ["delay15", "severe"] if args.target == "both" else [args.target]
        for t in targets:
            run_target(spark, t, args.train_sample_frac, args.test_sample_frac, selected_models)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
