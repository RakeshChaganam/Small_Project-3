
import argparse, time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lower, approx_count_distinct as acd, lit, udf
)
from pyspark.sql.types import StringType, DoubleType
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    LogisticRegression, RandomForestClassifier, GBTClassifier, MultilayerPerceptronClassifier
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

# Post-outcome / heavily leakage-prone columns for this dataset
LEAKY_COLS = {
    "PageValues",
    "ExitRates",
    "BounceRates",
    "ProductRelated_Duration",
    "Administrative_Duration",
    "Informational_Duration",
}

TARGET_COL = "Revenue"
POS_LABEL = 1.0

#CLI
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="CSV path (absolute recommended; use file://)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test_frac", type=float, default=0.30)  # 70/30
    p.add_argument("--max_ohe_cardinality", type=int, default=50)
    return p.parse_args()

#Column detection And Preprocessing
from pyspark.sql.types import StructField

def detect_columns(df):
    string_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, StringType)]
    string_cols = [c for c in string_cols if c not in LEAKY_COLS and c not in (TARGET_COL, "label", "weight")]
    numeric_cols = [c for c in df.columns if c not in string_cols and c not in LEAKY_COLS and c not in (TARGET_COL, "label", "weight")]
    return sorted(string_cols), sorted(numeric_cols)

def build_preprocessing_pipeline(df_train, max_ohe_cardinality, use_scaler):
    string_cols, numeric_cols = detect_columns(df_train)
    cards = {}
    if string_cols:
        row = df_train.agg(*[acd(col(c)).alias(c) for c in string_cols]).collect()[0].asDict()
        cards.update(row)

    indexers, ohe_in, ohe_out = [], [], []
    for c in string_cols:
        idx = f"{c}_idx"
        indexers.append(StringIndexer(inputCol=c, outputCol=idx, handleInvalid="keep"))
        if cards.get(c, max_ohe_cardinality + 1) <= max_ohe_cardinality:
            ohe_in.append(idx); ohe_out.append(f"{c}_ohe")

    enc = OneHotEncoder(inputCols=ohe_in, outputCols=ohe_out, handleInvalid="keep") if ohe_in else None
    feature_cols = numeric_cols + ohe_out
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_assembled", handleInvalid="keep")

    stages = indexers + ([enc] if enc else []) + [assembler]
    features_col = "features_assembled"
    if use_scaler:
        scaler = StandardScaler(inputCol="features_assembled", outputCol="features", withMean=True, withStd=True)
        stages.append(scaler)
        features_col = "features"

    return Pipeline(stages=stages), features_col, string_cols, numeric_cols, feature_cols

# Evaluation
def evaluate(preds):
    eval_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    eval_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    eval_prec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="precisionByLabel")
    eval_rec  = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="recallByLabel")
    auc = eval_auc.evaluate(preds)
    acc = eval_acc.evaluate(preds)
    try:
        prec_pos = eval_prec.evaluate(preds, {eval_prec.metricLabel: POS_LABEL})
        rec_pos  = eval_rec.evaluate(preds,  {eval_rec.metricLabel: POS_LABEL})
        prec_neg = eval_prec.evaluate(preds, {eval_prec.metricLabel: 0.0})
        rec_neg  = eval_rec.evaluate(preds,  {eval_rec.metricLabel: 0.0})
    except Exception:
        prec_pos = rec_pos = prec_neg = rec_neg = 0.0
    return {
        "AUC": round(float(auc), 3),
        "Accuracy": round(float(acc), 3),
        "Precision+": round(float(prec_pos), 3),
        "Recall+": round(float(rec_pos), 3),
        "Precision-": round(float(prec_neg), 3),
        "Recall-": round(float(rec_neg), 3),
    }

def confusion_counts(df):
    # df must have columns: label (0/1) and prediction (0/1)
    agg = (
        df.groupBy("label", "prediction").count()
          .withColumnRenamed("count", "n")
    )
    # Collect to driver (only 4 cells)
    d = {(r["label"], r["prediction"]): r["n"] for r in agg.collect()}
    tn = d.get((0.0, 0.0), 0)
    fp = d.get((0.0, 1.0), 0)
    fn = d.get((1.0, 0.0), 0)
    tp = d.get((1.0, 1.0), 0)
    return tn, fp, fn, tp

def print_header(df, leak_removed):
    total = df.count()
    pos = df.filter(col("label") == POS_LABEL).count()
    neg = total - pos
    print("\n================ DATA =================")
    df.printSchema()
    print(f"Total rows: {total:,}   Positives: {pos:,} ({pos/total:.1%})   Negatives: {neg:,} ({neg/total:.1%})")
    if leak_removed:
        print("Excluded (leakage) columns:", ", ".join(sorted(leak_removed)))
    print("======================================\n")

def print_feature_audit(title, string_cols, numeric_cols, feature_cols, used_scaled):
    print(f"{title}")
    print(f"  Used scaler: {used_scaled}")
    print(f"  Numeric cols ({len(numeric_cols)}): {', '.join(numeric_cols) if numeric_cols else '(none)'}")
    print(f"  Categorical cols ({len(string_cols)}): {', '.join(string_cols) if string_cols else '(none)'}")
    print(f"  Final feature inputs ({len(feature_cols)}): {', '.join(feature_cols) if feature_cols else '(none)'}\n")

def print_metrics_table(results):
    print("\nMODEL PERFORMANCE SUMMARY (TEST SET)")
    print("-" * 86)
    print(f"{'Model':22s} {'AUC':>7s} {'Acc':>7s} {'Prec+':>7s} {'Rec+':>7s} {'Prec-':>7s} {'Rec-':>7s} {'Train(s)':>9s} {'Pred(s)':>8s}")
    print("-" * 86)
    for name, r in results.items():
        print(f"{name:22s} {r['AUC']:7.3f} {r['Accuracy']:7.3f} {r['Precision+']:7.3f} {r['Recall+']:7.3f} "
              f"{r['Precision-']:7.3f} {r['Recall-']:7.3f} {r['train_time_sec']:9.2f} {r['predict_time_sec']:8.2f}")
    print("-" * 86 + "\n")

#Threshold tuning
def best_threshold_by_f1(prob_df, label_col="label", prob_col="probability", step=0.02):
    """
    prob_df must contain 'label' and 'probability' (Vector), typical from Spark classifiers.
    We compute prediction at various thresholds on driver-friendly counts (aggregate in Spark).
    """
    # Extract p1 = probability of positive class
    get_p1 = udf(lambda v: float(v[1]), DoubleType())
    base = prob_df.select(col(label_col).cast(DoubleType()).alias("label"), get_p1(col(prob_col)).alias("p1")).cache()

    # Try thresholds; compute F1 = 2*prec*rec/(prec+rec), with smoothing to avoid div-by-zero
    def f1_at_thresh(t):
        pred = base.select("label", (col("p1") >= lit(t)).cast("double").alias("prediction"))
        tn, fp, fn, tp = confusion_counts(pred)
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec  = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0
        return f1, prec, rec, tn, fp, fn, tp

    best = (0.5, -1.0, 0.0, 0.0, 0, 0, 0, 0)  # thresh, f1, prec, rec, tn, fp, fn, tp
    t = 0.05
    while t <= 0.95:
        f1, prec, rec, tn, fp, fn, tp = f1_at_thresh(round(t, 4))
        if f1 > best[1]:
            best = (round(t, 4), f1, prec, rec, tn, fp, fn, tp)
        t += step
    base.unpersist()
    return best  # tuple

def apply_threshold(prob_df, threshold):
    get_p1 = udf(lambda v: float(v[1]), DoubleType())
    return prob_df.select(
        col("label"),
        get_p1(col("probability")).alias("p1"),
        (get_p1(col("probability")) >= lit(threshold)).cast("double").alias("prediction"),
        "rawPrediction", "probability"
    )

def main():
    args = parse_args()
    spark = SparkSession.builder.appName("SparkML_NoLeak_Threshold_Tuned").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    print(f"Reading CSV: {args.data}")
    df = spark.read.option("header", True).option("inferSchema", True).csv(args.data)

    # Ensure boolean target
    if dict(df.dtypes).get(TARGET_COL) != "boolean":
        df = df.withColumn(TARGET_COL, when(lower(col(TARGET_COL)) == "true", True).otherwise(False))

    # Label, drop leakage cols
    df = df.withColumn("label", when(col(TARGET_COL) == True, POS_LABEL).otherwise(0.0))
    leak_removed = [c for c in LEAKY_COLS if c in df.columns]
    df = df.select([c for c in df.columns if c not in leak_removed])

    # 70/30 split (then 80/20 from train => train_fit/val_tune)
    train_df, test_df = df.randomSplit([1.0 - args.test_frac, args.test_frac], seed=args.seed)
    train_fit, val_tune = train_df.randomSplit([0.8, 0.2], seed=args.seed)

    # Class weights (positive gets higher weight)
    n_pos = train_fit.filter(col("label") == POS_LABEL).count()
    n_neg = train_fit.filter(col("label") == 0.0).count()
    pos_weight = float(n_neg) / float(max(1, n_pos))  
    train_fit = train_fit.withColumn("weight", when(col("label") == POS_LABEL, lit(pos_weight)).otherwise(lit(1.0)))
    val_tune  = val_tune.withColumn("weight", lit(1.0))
    test_df   = test_df.withColumn("weight", lit(1.0))

    # Preprocess (train-only fit)
    pre_scaled, feat_scaled, s_cols_s, n_cols_s, feat_inputs_s = build_preprocessing_pipeline(train_fit, args.max_ohe_cardinality, use_scaler=True)
    pre_unscaled, feat_unscaled, s_cols_u, n_cols_u, feat_inputs_u = build_preprocessing_pipeline(train_fit, args.max_ohe_cardinality, use_scaler=False)

    t0 = time.time()
    model_scaled = pre_scaled.fit(train_fit)
    model_unscaled = pre_unscaled.fit(train_fit)
    t_pre = time.time() - t0

    # Transform splits
    tf = lambda m, d, feat: m.transform(d).select(col(feat).alias("features"), "label", "weight")
    train_s = tf(model_scaled,   train_fit, feat_scaled)
    val_s   = tf(model_scaled,   val_tune,  feat_scaled)
    test_s  = tf(model_scaled,   test_df,   feat_scaled)

    train_u = tf(model_unscaled, train_fit, feat_unscaled)
    val_u   = tf(model_unscaled, val_tune,  feat_unscaled)
    test_u  = tf(model_unscaled, test_df,   feat_unscaled)


    print_header(df, leak_removed)
    print(f"Preprocessing fitted on TRAIN in {t_pre:.2f}s")
    print(f"Train rows: {train_fit.count():,}   Val rows: {val_tune.count():,}   Test rows: {test_df.count():,}\n")
    print_feature_audit("FEATURE AUDIT — Scaled branch (LR/MLP)", s_cols_s, n_cols_s, feat_inputs_s, used_scaled=True)
    print_feature_audit("FEATURE AUDIT — Unscaled branch (RF/GBT)", s_cols_u, n_cols_u, feat_inputs_u, used_scaled=False)

    results = {}

    def tune_and_eval(name, estimator, train, val, test, use_weight=True):
        # Train
        t1 = time.time()
        if use_weight and "weightCol" in estimator.extractParamMap():
            estimator.setParams(weightCol="weight")
        fitted = estimator.fit(train)
        t_train = time.time() - t1

        # Validation predictions
        val_pred = fitted.transform(val).select("label", "rawPrediction", "probability")

        # Tune threshold on validation by F1
        best_t, best_f1, b_prec, b_rec, tn, fp, fn, tp = best_threshold_by_f1(val_pred)

        # Test with tuned threshold
        t2 = time.time()
        test_prob = fitted.transform(test).select("label", "rawPrediction", "probability")
        test_th = apply_threshold(test_prob, best_t)
        t_pred = time.time() - t2

        # Evaluate
        m = evaluate(test_th)
        m["train_time_sec"] = round(t_train, 2)
        m["predict_time_sec"] = round(t_pred, 2)
        results[name] = m

        # Confusion + threshold summary
        TTN, TFP, TFN, TTP = confusion_counts(test_th)
        print(f"[{name}] Tuned threshold = {best_t:.2f} (Val F1={best_f1:.3f}, P={b_prec:.3f}, R={b_rec:.3f})")
        print(f"[{name}] Test Confusion Matrix: TN={TTN}  FP={TFP}  FN={TFN}  TP={TTP}\n")

    print("Training + tuning models...\n")

    # Logistic Regression (weighted)
    lr = LogisticRegression(featuresCol="features", labelCol="label",
                            maxIter=120, regParam=0.20, elasticNetParam=0.50)
    tune_and_eval("LogisticRegression", lr, train_s, val_s, test_s, use_weight=True)

    # Random Forest (weighted)
    rf = RandomForestClassifier(featuresCol="features", labelCol="label",
                                numTrees=400, maxDepth=10, minInstancesPerNode=5, seed=args.seed)
    tune_and_eval("RandomForest", rf, train_u, val_u, test_u, use_weight=True)

    # GBT (weighted)
    gbt = GBTClassifier(featuresCol="features", labelCol="label",
                        maxIter=150, maxDepth=6, stepSize=0.05, seed=args.seed)
    tune_and_eval("GBT", gbt, train_u, val_u, test_u, use_weight=True)

    # MLP (no weightCol supported)
    input_dim = train_s.select("features").first()[0].size
    layers = [input_dim, 64, 16, 2]
    mlp = MultilayerPerceptronClassifier(featuresCol="features", labelCol="label",
                                         layers=layers, maxIter=200, blockSize=128, stepSize=0.05, seed=args.seed)
    tune_and_eval("MLP", mlp, train_s, val_s, test_s, use_weight=False)

    print_metrics_table(results)
    spark.stop()

if __name__ == "__main__":
    main()

