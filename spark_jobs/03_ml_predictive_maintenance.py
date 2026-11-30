"""
MODULE M3: Predictive Maintenance with Apache Spark MLlib
---------------------------------------------------------
Reads the hourly aggregated operational features, engineers rolling 6-hour
lag/trend features, trains a Random Forest Classifier in Spark MLlib to
predict failures BEFORE they happen (12-hour lead window), evaluates
AUC-ROC / PR-AUC / F1, and writes scored predictions to `fact_predictions`.

Usage:
    python spark_jobs/03_ml_predictive_maintenance.py
"""

import json
import os
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

INPUT_GOLD_CSV = "data/gold_exports/fact_operations_metropt3.csv"
METRICS_OUT = "benchmarks/ml_evaluation_metrics.json"


def build_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("SmartFactory_MLlib_Predictive_Maintenance")
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def main():
    if not os.path.exists(INPUT_GOLD_CSV):
        raise FileNotFoundError(
            f"Input file '{INPUT_GOLD_CSV}' not found. Run M2 (02_etl_bronze_to_silver_gold.py) first."
        )

    os.makedirs("benchmarks", exist_ok=True)
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.option("header", True).option("inferSchema", True).csv(INPUT_GOLD_CSV)

    # 1. FEATURE ENGINEERING: Rolling 6-hour stats + 12-hour lead target
    w_past_6h = Window.partitionBy("machine_id").orderBy("time_id").rowsBetween(-5, 0)
    w_future_12h = Window.partitionBy("machine_id").orderBy("time_id").rowsBetween(1, 12)

    df_feat = (
        df
        .withColumn("oil_temp_roll6h_avg", F.avg("avg_oil_temp_c").over(w_past_6h))
        .withColumn("dv_press_roll6h_max", F.max("avg_dv_pressure_bar").over(w_past_6h))
        .withColumn("motor_curr_roll6h_avg", F.avg("avg_motor_current_a").over(w_past_6h))
        .withColumn("anomaly_roll6h_sum", F.sum("anomaly_count").over(w_past_6h))
        .withColumn("label", F.coalesce(F.max("is_failed").over(w_future_12h), F.lit(0)).cast("double"))
        .na.fill(0.0)
    )

    feature_cols = [
        "avg_tp2_bar", "avg_tp3_bar", "avg_h1_bar", "avg_dv_pressure_bar",
        "avg_reservoirs_bar", "avg_oil_temp_c", "max_oil_temp_c",
        "avg_motor_current_a", "comp_active_ratio", "lps_alarm_count",
        "anomaly_count", "oil_temp_roll6h_avg", "dv_press_roll6h_max",
        "motor_curr_roll6h_avg", "anomaly_roll6h_sum",
    ]

    total_cnt = df_feat.count()
    pos_cnt = max(df_feat.filter(F.col("label") == 1.0).count(), 1)
    neg_cnt = max(total_cnt - pos_cnt, 1)
    pos_weight = float(neg_cnt) / float(pos_cnt)

    df_feat = df_feat.withColumn(
        "class_weight",
        F.when(F.col("label") == 1.0, F.lit(pos_weight)).otherwise(F.lit(1.0))
    )

    # Time-based split (First 65% train, last 35% test — prevents data leakage!)
    cutoff = df_feat.approxQuantile("time_id", [0.65], 0.01)[0]
    train_df = df_feat.filter(F.col("time_id") <= cutoff)
    test_df = df_feat.filter(F.col("time_id") > cutoff)

    print(f"[ML] Train rows: {train_df.count():,} | Test rows: {test_df.count():,} | Pos weight: {pos_weight:.2f}")

    # 2. TRAIN SPARK MLLIB PIPELINE
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features", handleInvalid="skip")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)
    rf = RandomForestClassifier(
        labelCol="label",
        featuresCol="features",
        weightCol="class_weight",
        numTrees=80,
        maxDepth=8,
        seed=42,
    )

    pipeline = Pipeline(stages=[assembler, scaler, rf])
    model = pipeline.fit(train_df)
    preds_test = model.transform(test_df)

    # 3. EVALUATE & SAVE METRICS + FEATURE IMPORTANCE
    auc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    pr_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
    f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

    rf_model = model.stages[-1]
    importances = sorted(
        zip(feature_cols, [round(float(x), 4) for x in rf_model.featureImportances]),
        key=lambda x: x[1],
        reverse=True,
    )

    metrics = {
        "model": "SparkML_RandomForest_v1",
        "train_rows": train_df.count(),
        "test_rows": test_df.count(),
        "roc_auc": round(auc_eval.evaluate(preds_test), 4),
        "pr_auc": round(pr_eval.evaluate(preds_test), 4),
        "f1_score": round(f1_eval.evaluate(preds_test), 4),
        "top_features": [{"feature": k, "importance": v} for k, v in importances[:8]],
    }
    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[ML METRICS] Saved to {METRICS_OUT}:\n{json.dumps(metrics, indent=2)}")

    # 4. SCORE FULL DATASET & EXPORT FOR GOLD `fact_predictions`
    from pyspark.ml.functions import vector_to_array

    scored = (
        model.transform(df_feat)
        .withColumn("prob_array", vector_to_array("probability"))
        .withColumn("failure_probability", F.round(F.col("prob_array")[1], 4))
        .withColumn(
            "risk_tier",
            F.when(F.col("failure_probability") >= 0.80, "Critical")
             .when(F.col("failure_probability") >= 0.60, "High")
             .when(F.col("failure_probability") >= 0.35, "Medium")
             .otherwise("Low")
        )
        .withColumn("predicted_failure_id", F.when(F.col("failure_probability") >= 0.35, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("estimated_loss_usd", F.round(F.col("failure_probability") * F.lit(21200.0), 2))
        .withColumn("model_version", F.lit("SparkML_RF_v1"))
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
