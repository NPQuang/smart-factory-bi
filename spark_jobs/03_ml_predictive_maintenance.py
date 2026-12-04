"""
MODULE M3: Predictive Maintenance with Apache Spark MLlib (v4 — High-Recall)
---------------------------------------------------------------------------
Engineers 14-day healthy lagged Z-scores (excluding last 72h so multi-day
leaks never contaminate their own baseline) + APU pneumatic persistence
features, benchmarks RF vs. GBT vs. Regularized Logistic Regression on a
leak-free chronological split (12-hour lead window), calibrates the alert
threshold strictly on training data using cost-aware F2-score (with a
precision floor to prevent false-alarm spam), and loads the winning model's
predictions into PostgreSQL `fact_predictions`.

Usage:
    python spark_jobs/03_ml_predictive_maintenance.py
"""

import json
import os
import numpy as np
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    RandomForestClassifier,
    GBTClassifier,
    LogisticRegression,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

INPUT_GOLD_CSV = "data/gold_exports/fact_operations_metropt3.csv"
METRICS_OUT = "benchmarks/ml_evaluation_metrics.json"
SPLIT_QUANTILE = 0.58  # Trains on Apr 18 + May 29-30; tests out-of-time on Jun 5-7 + Jul 15


def build_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("SmartFactory_MLlib_Predictive_Maintenance_v4")
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def add_lagged_zscore(df, col_name: str, out_name: str, window_spec):
    """Computes (x - mean_lagged) / std_lagged safely without NaN/Inf."""
    mean_col = F.coalesce(F.avg(col_name).over(window_spec), F.col(col_name))
    std_raw = F.coalesce(F.stddev(col_name).over(window_spec), F.lit(1.0))
    std_safe = F.when(std_raw < F.lit(1e-4), F.lit(1.0)).otherwise(std_raw)
    z_raw = (F.col(col_name) - mean_col) / std_safe
    return df.withColumn(
        out_name,
        F.when(z_raw > 8.0, 8.0).when(z_raw < -8.0, -8.0).otherwise(z_raw),
    )


def calibrate_threshold_on_train(preds_train, beta: float = 2.0, min_precision: float = 0.35) -> float:
    """
    Finds the F-beta optimal alert threshold strictly on training data (zero test leakage).
    beta=2.0 weights Recall 2x over Precision (reflecting $21.2k breakdown vs $400 inspection),
    while min_precision prevents degenerate all-positive predictions.
    """
    pdf = (
        preds_train
        .withColumn("prob_pos", vector_to_array("probability")[1])
        .select("label", "prob_pos")
        .toPandas()
    )
    y_true = pdf["label"].values.astype(int)
    probs = pdf["prob_pos"].values
    beta2 = beta * beta

    best_thr, best_score = 0.50, -1.0
    fallback_thr, fallback_score = 0.50, -1.0

    for thr in np.linspace(0.20, 0.75, 23):
        y_hat = (probs >= thr).astype(int)
        tp = int(((y_true == 1) & (y_hat == 1)).sum())
        fp = int(((y_true == 0) & (y_hat == 1)).sum())
        fn = int(((y_true == 1) & (y_hat == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = (beta2 * prec + rec)
        f_beta = ((1.0 + beta2) * prec * rec / denom) if denom > 0 else 0.0

        if f_beta > fallback_score:
            fallback_score = f_beta
            fallback_thr = float(round(thr, 3))

        if prec >= min_precision and f_beta > best_score:
            best_score = f_beta
            best_thr = float(round(thr, 3))

    return best_thr if best_score >= 0.0 else fallback_thr


def extract_feature_importances(stage_model, feature_cols) -> list:
    """Supports tree-based featureImportances and LogisticRegression |coefficients|."""
    if hasattr(stage_model, "featureImportances"):
        raw = [float(x) for x in stage_model.featureImportances]
    elif hasattr(stage_model, "coefficients"):
        abs_c = [abs(float(x)) for x in stage_model.coefficients]
        total = sum(abs_c) or 1.0
        raw = [c / total for c in abs_c]
    else:
        raw = [0.0] * len(feature_cols)

    ranked = sorted(
        zip(feature_cols, [round(v, 4) for v in raw]),
        key=lambda x: x[1],
        reverse=True,
    )
    return [{"feature": k, "importance": v} for k, v in ranked[:10]]


def evaluate_model(preds_test, feature_cols, stage_model, model_name: str, threshold: float) -> dict:
    """Computes ROC-AUC, PR-AUC, Precision, Recall, F1, F2, and False Positive Rate."""
    auc_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    pr_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )

    roc_auc = round(float(auc_eval.evaluate(preds_test)), 4)
    pr_auc = round(float(pr_eval.evaluate(preds_test)), 4)

    preds_eval = (
        preds_test
        .withColumn("prob_pos", vector_to_array("probability")[1])
        .withColumn("alert_pred", F.when(F.col("prob_pos") >= F.lit(threshold), 1.0).otherwise(0.0))
    )

    cm_row = (
        preds_eval.agg(
            F.sum(F.when((F.col("label") == 1.0) & (F.col("alert_pred") == 1.0), 1).otherwise(0)).alias("tp"),
            F.sum(F.when((F.col("label") == 0.0) & (F.col("alert_pred") == 1.0), 1).otherwise(0)).alias("fp"),
            F.sum(F.when((F.col("label") == 1.0) & (F.col("alert_pred") == 0.0), 1).otherwise(0)).alias("fn"),
            F.sum(F.when((F.col("label") == 0.0) & (F.col("alert_pred") == 0.0), 1).otherwise(0)).alias("tn"),
            F.max("prob_pos").alias("max_prob"),
        )
        .collect()[0]
    )
    tp, fp, fn, tn = int(cm_row["tp"]), int(cm_row["fp"]), int(cm_row["fn"]), int(cm_row["tn"])
    max_prob = round(float(cm_row["max_prob"]), 4)

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    f2 = round(5 * precision * recall / (4 * precision + recall), 4) if (4 * precision + recall) > 0 else 0.0

    return {
        "model": model_name,
        "alert_threshold": threshold,
        "max_test_probability": max_prob,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "positive_precision": precision,
        "positive_recall": recall,
        "positive_f1": f1,
        "positive_f2": f2,
        "false_positive_rate": fpr,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "top_features": extract_feature_importances(stage_model, feature_cols),
    }


def main():
    if not os.path.exists(INPUT_GOLD_CSV):
        raise FileNotFoundError(
            f"Input file '{INPUT_GOLD_CSV}' not found. Run M2 (02_etl_bronze_to_silver_gold.py) first."
        )

    os.makedirs("benchmarks", exist_ok=True)
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.option("header", True).option("inferSchema", True).csv(INPUT_GOLD_CSV)

    # 1. FEATURE ENGINEERING: 14-day healthy baseline (-336h to -72h) + persistence features
    w_past_6h = Window.partitionBy("machine_id").orderBy("time_id").rowsBetween(-5, 0)
    w_past_24h = Window.partitionBy("machine_id").orderBy("time_id").rowsBetween(-23, 0)
    w_past_72h = Window.partitionBy("machine_id").orderBy("time_id").rowsBetween(-71, 0)
    w_lag_14d = Window.partitionBy("machine_id").orderBy("time_id").rowsBetween(-336, -72)
    w_future_12h = Window.partitionBy("machine_id").orderBy("time_id").rowsBetween(1, 12)

    df_feat = (
        df
        # Mechanical & pneumatic interaction features
        .withColumn("pressure_diff_tp3_res", F.col("avg_tp3_bar") - F.col("avg_reservoirs_bar"))
        .withColumn("pressure_ratio_tp2_tp3", F.col("avg_tp2_bar") / (F.col("avg_tp3_bar") + F.lit(0.1)))
        .withColumn("dv_to_tp2_ratio", F.col("avg_dv_pressure_bar") / (F.col("avg_tp2_bar") + F.lit(0.1)))
        .withColumn("oil_temp_spread", F.col("max_oil_temp_c") - F.col("avg_oil_temp_c"))
        .withColumn("active_load_intensity", F.col("avg_motor_current_a") * (F.lit(1.0) - F.col("comp_active_ratio")))
        .withColumn("is_dv_elevated", F.when(F.col("avg_dv_pressure_bar") > F.lit(0.05), F.lit(1.0)).otherwise(F.lit(0.0)))
        # Multi-hour persistence indicators (detects sustained leaks)
        .withColumn("dv_press_roll6h_max", F.max("avg_dv_pressure_bar").over(w_past_6h))
        .withColumn("dv_press_roll24h_avg", F.avg("avg_dv_pressure_bar").over(w_past_24h))
        .withColumn("dv_press_roll24h_max", F.max("avg_dv_pressure_bar").over(w_past_24h))
        .withColumn("dv_active_hours_24h", F.sum("is_dv_elevated").over(w_past_24h))
        .withColumn("tp2_roll6h_avg", F.avg("avg_tp2_bar").over(w_past_6h))
        .withColumn("tp2_roll24h_max", F.max("avg_tp2_bar").over(w_past_24h))
        .withColumn("motor_curr_roll6h_avg", F.avg("avg_motor_current_a").over(w_past_6h))
        .withColumn("comp_ratio_roll6h_avg", F.avg("comp_active_ratio").over(w_past_6h))
        .withColumn("comp_ratio_roll24h_min", F.min("comp_active_ratio").over(w_past_24h))
        .withColumn("anomaly_roll6h_sum", F.sum("anomaly_count").over(w_past_6h))
        .withColumn("anomaly_roll24h_sum", F.sum("anomaly_count").over(w_past_24h))
        .withColumn("anomaly_roll72h_sum", F.sum("anomaly_count").over(w_past_72h))
        .withColumn("lps_roll24h_sum", F.sum("lps_alarm_count").over(w_past_24h))
        # Target: any failure occurring in the next 1 to 12 hours
        .withColumn("label", F.coalesce(F.max("is_failed").over(w_future_12h), F.lit(0)).cast("double"))
    )

    # Drift-immune 14-day healthy Z-scores (excludes last 72h so multi-day leaks stay elevated)
    df_feat = add_lagged_zscore(df_feat, "avg_oil_temp_c", "oil_temp_z14d", w_lag_14d)
    df_feat = add_lagged_zscore(df_feat, "avg_dv_pressure_bar", "dv_press_z14d", w_lag_14d)
    df_feat = add_lagged_zscore(df_feat, "avg_tp2_bar", "tp2_z14d", w_lag_14d)
    df_feat = add_lagged_zscore(df_feat, "avg_tp3_bar", "tp3_z14d", w_lag_14d)
    df_feat = add_lagged_zscore(df_feat, "avg_motor_current_a", "motor_curr_z14d", w_lag_14d)
    df_feat = add_lagged_zscore(df_feat, "comp_active_ratio", "comp_ratio_z14d", w_lag_14d)
    df_feat = df_feat.na.fill(0.0)

    feature_cols = [
        # Core pneumatic & electrical readings (excluding raw seasonal oil_temp)
        "avg_tp2_bar", "avg_tp3_bar", "avg_h1_bar", "avg_dv_pressure_bar",
        "avg_reservoirs_bar", "avg_motor_current_a", "comp_active_ratio",
        "lps_alarm_count", "anomaly_count",
        # APU physical interactions
        "pressure_diff_tp3_res", "pressure_ratio_tp2_tp3", "dv_to_tp2_ratio",
        "oil_temp_spread", "active_load_intensity",
        # Multi-hour persistence
        "dv_press_roll6h_max", "dv_press_roll24h_avg", "dv_press_roll24h_max",
        "dv_active_hours_24h", "tp2_roll6h_avg", "tp2_roll24h_max",
        "motor_curr_roll6h_avg", "comp_ratio_roll6h_avg", "comp_ratio_roll24h_min",
        "anomaly_roll6h_sum", "anomaly_roll24h_sum", "anomaly_roll72h_sum", "lps_roll24h_sum",
        # 14-day healthy lagged Z-scores
        "oil_temp_z14d", "dv_press_z14d", "tp2_z14d",
        "tp3_z14d", "motor_curr_z14d", "comp_ratio_z14d",
    ]

    # 2. CHRONOLOGICAL SPLIT (Zero leakage)
    cutoff = df_feat.approxQuantile("time_id", [SPLIT_QUANTILE], 0.005)[0]
    train_df = df_feat.filter(F.col("time_id") <= cutoff)
    test_df = df_feat.filter(F.col("time_id") > cutoff)

    train_cnt = train_df.count()
    test_cnt = test_df.count()
    train_pos = max(train_df.filter(F.col("label") == 1.0).count(), 1)
    test_pos = test_df.filter(F.col("label") == 1.0).count()
    train_neg = max(train_cnt - train_pos, 1)

    pos_weight = float(train_neg) / float(train_pos)
    train_df = train_df.withColumn(
        "class_weight",
        F.when(F.col("label") == 1.0, F.lit(pos_weight)).otherwise(F.lit(1.0)),
    ).cache()

    print(
        f"[ML SPLIT] Cutoff time_id={cutoff} ({SPLIT_QUANTILE:.0%}) | "
        f"Train={train_cnt:,} (pos={train_pos}) | Test={test_cnt:,} (pos={test_pos}) | "
        f"Pos weight={pos_weight:.2f}"
    )

    # 3. SPARK MLLIB BENCHMARK (RF vs. GBT vs. ElasticNet LogReg vs. L2 LogReg)
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features", handleInvalid="skip")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)

    candidates = [
        (
            "SparkML_RF_v4",
            RandomForestClassifier(
                labelCol="label",
                featuresCol="features",
                weightCol="class_weight",
                numTrees=150,
                maxDepth=4,
                minInstancesPerNode=10,
                featureSubsetStrategy="sqrt",
                subsamplingRate=0.8,
                seed=42,
            ),
        ),
        (
            "SparkML_GBT_v4",
            GBTClassifier(
                labelCol="label",
                featuresCol="features",
                weightCol="class_weight",
                maxIter=30,
                maxDepth=3,
                minInstancesPerNode=10,
                stepSize=0.05,
                subsamplingRate=0.8,
                seed=42,
            ),
        ),
        (
            "SparkML_LogReg_EN_v4",
            LogisticRegression(
                labelCol="label",
                featuresCol="features",
                weightCol="class_weight",
                maxIter=100,
                regParam=0.15,
                elasticNetParam=0.2,
            ),
        ),
        (
            "SparkML_LogReg_L2_v4",
            LogisticRegression(
                labelCol="label",
                featuresCol="features",
                weightCol="class_weight",
                maxIter=100,
                regParam=0.40,
                elasticNetParam=0.0,
            ),
        ),
    ]

    comparison = []
    best_model = None
    best_result = None

    for name, clf in candidates:
        print(f"[ML TRAIN] Fitting {name}...")
        pipeline = Pipeline(stages=[assembler, scaler, clf])
        fitted = pipeline.fit(train_df)

        # Cost-aware F2 calibration strictly on train_df (zero test leakage)
        thr = calibrate_threshold_on_train(fitted.transform(train_df), beta=2.0, min_precision=0.35)
        preds_test = fitted.transform(test_df)
        res = evaluate_model(preds_test, feature_cols, fitted.stages[-1], name, thr)
        comparison.append(res)

        cm = res["confusion_matrix"]
        print(
            f"[ML RESULT] {name} -> ROC-AUC: {res['roc_auc']} | PR-AUC: {res['pr_auc']} | "
            f"Pos-P: {res['positive_precision']} | Pos-R: {res['positive_recall']} | "
            f"Pos-F1: {res['positive_f1']} | Pos-F2: {res['positive_f2']} | FPR: {res['false_positive_rate']} | "
            f"thr={thr} (TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']})"
        )

        # Select winner by highest PR-AUC (primary metric for imbalanced predictive maintenance)
        if best_result is None or (res["pr_auc"], res["roc_auc"]) > (best_result["pr_auc"], best_result["roc_auc"]):
            best_result = res
            best_model = fitted

    # 4. SAVE BENCHMARK METRICS JSON
    metrics = {
        "model": best_result["model"],
        "split_quantile": SPLIT_QUANTILE,
        "alert_threshold": best_result["alert_threshold"],
        "train_rows": train_cnt,
        "train_positive_rows": train_pos,
        "test_rows": test_cnt,
        "test_positive_rows": test_pos,
        "roc_auc": best_result["roc_auc"],
        "pr_auc": best_result["pr_auc"],
        "f1_score": best_result["positive_f1"],
        "f2_score": best_result["positive_f2"],
        "positive_precision": best_result["positive_precision"],
        "positive_recall": best_result["positive_recall"],
        "false_positive_rate": best_result["false_positive_rate"],
        "confusion_matrix": best_result["confusion_matrix"],
        "top_features": best_result["top_features"],
        "model_comparison": comparison,
    }
    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(
        f"\n[ML WINNER] {best_result['model']} "
        f"(ROC-AUC={best_result['roc_auc']}, PR-AUC={best_result['pr_auc']}, "
        f"Recall={best_result['positive_recall']}, FPR={best_result['false_positive_rate']}) "
        f"saved to {METRICS_OUT}"
    )

    # 5. SCORE FULL DATASET & EXPORT FOR GOLD `fact_predictions`
    win_thr = best_result["alert_threshold"]
    high_thr = min(round(win_thr + 0.15, 2), 0.75)
    crit_thr = min(round(win_thr + 0.30, 2), 0.85)

    scored = (
        best_model.transform(df_feat)
        .withColumn("prob_array", vector_to_array("probability"))
        .withColumn("failure_probability", F.round(F.col("prob_array")[1], 4))
        .withColumn(
            "risk_tier",
            F.when(F.col("failure_probability") >= F.lit(crit_thr), "Critical")
             .when(F.col("failure_probability") >= F.lit(high_thr), "High")
             .when(F.col("failure_probability") >= F.lit(win_thr), "Medium")
             .otherwise("Low")
        )
        .withColumn("predicted_failure_id", F.when(F.col("failure_probability") >= F.lit(win_thr), F.lit(1)).otherwise(F.lit(0)))
        .withColumn("estimated_loss_usd", F.round(F.col("failure_probability") * F.lit(21200.0), 2))
        .withColumn("model_version", F.lit(best_result["model"]))
        .select(
            "time_id", "machine_id", "predicted_failure_id",
            "failure_probability", "risk_tier",
            F.col("label").cast("int").alias("actual_failed_next_12h"),
            "estimated_loss_usd", "model_version"
        )
    )

    out_pd = scored.toPandas()
    out_pd.to_csv("data/gold_exports/fact_predictions_metropt3.csv", index=False)
    print(f"[OK] Exported {len(out_pd):,} scored predictions to data/gold_exports/fact_predictions_metropt3.csv")

    try:
        push_predictions_to_postgres(out_pd)
    except Exception as exc:
        print(f"[WARN] Could not write predictions to PostgreSQL ({exc}).")

    spark.stop()


def push_predictions_to_postgres(df_pred):
    import psycopg2
    from psycopg2.extras import execute_values

    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "smart_factory_dw"),
        user=os.getenv("POSTGRES_USER", "dw_admin"),
        password=os.getenv("POSTGRES_PASSWORD", "dw_password123"),
    )
    cur = conn.cursor()
    cur.execute("DELETE FROM fact_predictions WHERE machine_id = 'APU-01';")
    cols = list(df_pred.columns)
    values = [tuple(r) for r in df_pred.itertuples(index=False, name=None)]
    execute_values(cur, f"INSERT INTO fact_predictions ({', '.join(cols)}) VALUES %s", values, page_size=1000)
    conn.commit()
    cur.close()
    conn.close()
    print("[OK] Loaded Spark MLlib predictions into PostgreSQL `fact_predictions`!")


if __name__ == "__main__":
    main()