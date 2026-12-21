import argparse
import csv
import json
import shutil
from decimal import Decimal
from pathlib import Path

from pyspark.sql import SparkSession, Window, functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DecimalType,
)
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.functions import vector_to_array

PROFILE = [
    "CUST_ID", "OPEN_ORG_NUM", "IDF_TYP_CD", "GENDER", "bad_good",
    "CUST_ACCOUNT_CNT", "CUST_PRODUCT_CNT", "CUST_TENURE_MONTHS",
    "CUST_ACCOUNT_OPEN_CNT", "CUST_ACCOUNT_LOST_CNT",
]
FINANCE = [
    "CUST_ID", "CUST_AUM", "CUST_ASSET_AMT", "CUST_DEBT_AMT",
    "CUST_SAVING_AMT", "CUST_FINA_AMT", "CUST_FOND_AMT",
    "CUST_NADEBT_AMT", "DR_AMT", "DR_CNT", "CR_AMT", "CR_CNT",
]
SEED = 42


def tab(values):
    return "\t".join(str(x) for x in values)


def write_rdd(rdd, path):
    # Spark 先写入临时目录，再取唯一的结果分片，符合实验文件命名要求。
    path = Path(path)
    tmp = path.with_name(path.name + ".spark_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    rdd.coalesce(1).saveAsTextFile("file:" + str(tmp))
    parts = list(tmp.glob("part-*"))
    if len(parts) != 1:
        raise RuntimeError(f"Unexpected Spark output: {parts}")
    parts[0].replace(path)
    shutil.rmtree(tmp)


def read_rdd(sc, path, columns):
    lines = sc.textFile("file:" + str(path))
    head = ",".join(columns)
    return lines.filter(lambda s: s.lstrip("\ufeff") != head).map(
        lambda s: next(csv.reader([s]))
    ).map(lambda r: (r[0], r[1:]))


def run_rdd(spark, profile, finance, out):
    sc = spark.sparkContext
    p = read_rdd(sc, profile, PROFILE)
    f = read_rdd(sc, finance, FINANCE)
    merged = p.join(f).map(lambda x: [x[0]] + x[1][0] + x[1][1]).cache()
    assert merged.filter(lambda r: len(r) != 21).isEmpty()
    print("RDD merged count:", merged.count(), flush=True)
    write_rdd(merged.map(tab), out / "result1_1")

    def org_values(r):
        return r[1], (1, Decimal(r[10]), Decimal(r[12]), int(r[4] == "1"))

    def add(a, b):
        return tuple(x + y for x, y in zip(a, b))

    org = merged.map(org_values).reduceByKey(add).sortByKey()
    write_rdd(org.map(lambda x: x[0] + "\t" + ",".join([
        str(x[1][0]), f"{x[1][1]:.2f}", f"{x[1][2]:.2f}", str(x[1][3])
    ])), out / "result1_2")

    def active_values(r):
        active = int(int(r[18]) + int(r[20]) >= 1 and int(r[6]) >= 2)
        return r[1], (active, 1)

    active = merged.map(active_values).reduceByKey(add).sortBy(
        lambda x: (-x[1][0] / x[1][1], x[0])
    )
    write_rdd(active.map(lambda x: tab([
        x[0], x[1][0], x[1][1], f"{100*x[1][0]/x[1][1]:.4f}%"
    ])), out / "result1_3")
    merged.unpersist()


def load_tables(spark, profile, finance):
    p_schema = StructType([
        StructField(c, StringType() if c in PROFILE[:4] else IntegerType(), True)
        for c in PROFILE
    ])
    f_schema = StructType([
        StructField(
            c, StringType() if c == "CUST_ID" else
            IntegerType() if c in ("DR_CNT", "CR_CNT") else DecimalType(24, 6), True
        ) for c in FINANCE
    ])
    p = spark.read.option("header", True).option("mode", "FAILFAST").schema(p_schema).csv("file:" + str(profile))
    f = spark.read.option("header", True).option("mode", "FAILFAST").schema(f_schema).csv("file:" + str(finance))
    p.createOrReplaceTempView("profile")
    f.createOrReplaceTempView("finance")
    return p.join(f, "CUST_ID", "inner")


def run_sql(spark, out):
    q1 = """
        SELECT p.OPEN_ORG_NUM, COUNT(*) AS customer_count,
               AVG(f.CUST_AUM) AS avg_aum
        FROM profile p JOIN finance f ON p.CUST_ID = f.CUST_ID
        GROUP BY p.OPEN_ORG_NUM HAVING COUNT(*) >= 100
        ORDER BY avg_aum DESC, p.OPEN_ORG_NUM ASC LIMIT 10
    """
    q2 = """
        SELECT IDF_TYP_CD, CUST_ID, CUST_AUM
        FROM (
            SELECT p.IDF_TYP_CD, p.CUST_ID, f.CUST_AUM,
                   ROW_NUMBER() OVER (
                       PARTITION BY p.IDF_TYP_CD ORDER BY f.CUST_AUM DESC, p.CUST_ID ASC
                   ) AS rn
            FROM profile p JOIN finance f ON p.CUST_ID = f.CUST_ID
        ) ranked
        WHERE rn <= 3 ORDER BY IDF_TYP_CD, rn
    """
    q3 = """
        WITH bands AS (
            SELECT CASE
                WHEN p.CUST_PRODUCT_CNT BETWEEN 0 AND 1 THEN 1
                WHEN p.CUST_PRODUCT_CNT BETWEEN 2 AND 3 THEN 2
                WHEN p.CUST_PRODUCT_CNT BETWEEN 4 AND 5 THEN 3
                WHEN p.CUST_PRODUCT_CNT BETWEEN 6 AND 8 THEN 4
                WHEN p.CUST_PRODUCT_CNT BETWEEN 9 AND 16 THEN 5
            END AS band, p.bad_good, f.CUST_AUM,
            CASE WHEN p.CUST_ACCOUNT_OPEN_CNT = 0 THEN 0.0
                 ELSE CAST(p.CUST_ACCOUNT_LOST_CNT AS DOUBLE) / p.CUST_ACCOUNT_OPEN_CNT
            END AS loss_rate
            FROM profile p JOIN finance f ON p.CUST_ID = f.CUST_ID
        )
        SELECT band, COUNT(*) AS customer_count, AVG(bad_good)*100 AS bad_rate,
               AVG(CUST_AUM) AS avg_aum, AVG(loss_rate)*100 AS avg_loss_rate
        FROM bands GROUP BY band ORDER BY band
    """
    write_rdd(spark.sql(q1).rdd.map(lambda r: tab([r[0], r[1], f"{r[2]:.2f}"])), out / "result2_1")
    write_rdd(spark.sql(q2).rdd.map(lambda r: tab([r[0], r[1], f"{r[2]:.2f}"])), out / "result2_2")
    bands = {1: "0-1", 2: "2-3", 3: "4-5", 4: "6-8", 5: "9-16"}
    write_rdd(spark.sql(q3).rdd.map(lambda r: tab([
        bands[r[0]], r[1], f"{r[2]:.4f}%", f"{r[3]:.2f}", f"{r[4]:.4f}%"
    ])), out / "result2_3")


def run_ml(joined, out):
    # 不使用客户号、常量月份列和重复的 CUST_ASSET_AMT。
    cats = ["IDF_TYP_CD", "GENDER", "OPEN_ORG_NUM"]
    nums = [
        "CUST_ACCOUNT_CNT", "CUST_PRODUCT_CNT", "CUST_ACCOUNT_OPEN_CNT",
        "CUST_ACCOUNT_LOST_CNT", "CUST_AUM", "CUST_DEBT_AMT",
        "CUST_SAVING_AMT", "CUST_FINA_AMT", "CUST_FOND_AMT", "CUST_NADEBT_AMT",
        "DR_AMT", "DR_CNT", "CR_AMT", "CR_CNT",
    ]
    data = joined.select("CUST_ID", F.col("bad_good").cast("double").alias("label"),
                         *cats, *[F.col(c).cast("double").alias(c) for c in nums])
    data = data.dropna(subset=["CUST_ID", "label"] + nums).fillna("UNKNOWN", subset=cats)
    data = data.filter(F.col("label").isin(0.0, 1.0))
    # 对非负的重尾金融计量做 log1p 变换；有负值时保持符号。
    for c in nums:
        data = data.withColumn(c, F.signum(F.col(c)) * F.log1p(F.abs(F.col(c))))
    # 固定分区和排序，使随机划分在相同 Spark 版本与配置下可复现。
    data = data.repartition(8, "CUST_ID").sortWithinPartitions("CUST_ID")
    train, test = data.randomSplit([0.7, 0.3], seed=SEED)
    train = train.cache()
    test = test.cache()
    train_counts = {int(r["label"]): r["count"] for r in train.groupBy("label").count().collect()}
    test_counts = {int(r["label"]): r["count"] for r in test.groupBy("label").count().collect()}
    if min(train_counts.get(0, 0), train_counts.get(1, 0)) == 0:
        raise RuntimeError("Training set lacks one class")
    n = sum(train_counts.values())
    w0, w1 = n / (2 * train_counts[0]), n / (2 * train_counts[1])
    weighted = train.withColumn("weight", F.when(F.col("label") == 1, w1).otherwise(w0))

    indexed = [c + "_idx" for c in cats]
    encoded = [c + "_vec" for c in cats]
    stages = [StringIndexer(inputCol=c, outputCol=i, handleInvalid="keep") for c, i in zip(cats, indexed)]
    stages += [OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid="keep"),
               VectorAssembler(inputCols=nums + encoded, outputCol="features"),
               LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight",
                                  maxIter=40, regParam=0.01, elasticNetParam=0.0, threshold=0.5)]
    model = Pipeline(stages=stages).fit(weighted)
    predictions = model.transform(test).select("CUST_ID", "prediction", "label", "rawPrediction").cache()
    counts = {(int(r["label"]), int(r["prediction"])): r["count"]
              for r in predictions.groupBy("label", "prediction").count().collect()}
    tp, tn, fp, fn = (counts.get(k, 0) for k in [(1, 1), (0, 0), (0, 1), (1, 0)])
    ratio = lambda a, b: a / b if b else 0.0
    metrics = {
        "spark_version": joined.sparkSession.version,
        "seed": SEED, "train_count": sum(train_counts.values()), "test_count": sum(test_counts.values()),
        "train_class_counts": train_counts, "test_class_counts": test_counts,
        "class_weights": {"0": w0, "1": w1},
        "ROC_AUC": BinaryClassificationEvaluator(metricName="areaUnderROC", numBins=0).evaluate(predictions),
        "PR_AUC": BinaryClassificationEvaluator(metricName="areaUnderPR", numBins=0).evaluate(predictions),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Precision": ratio(tp, tp + fp), "Recall": ratio(tp, tp + fn),
    }
    assert tp + tn + fp + fn == metrics["test_count"]
    # 使用 Spark 对分类分数降序累计 TP/FP；仅抽样曲线点供绘图，
    # AUC 的数值仍采用上面的 Spark BinaryClassificationEvaluator 精确结果。
    score_counts = predictions.withColumn("score", vector_to_array("rawPrediction")[1]).groupBy("score").agg(
        F.sum("label").alias("pos"), F.count("*").alias("total"))
    w = Window.orderBy(F.desc("score")).rowsBetween(Window.unboundedPreceding, Window.currentRow)
    curve = score_counts.withColumn("cum_pos", F.sum("pos").over(w)).withColumn("cum_total", F.sum("total").over(w))
    curve = curve.withColumn("idx", F.row_number().over(Window.orderBy(F.desc("score"))))
    stride = max(1, (metrics["test_count"] + 999) // 1000)
    points = curve.filter((F.col("idx") % stride == 0) | (F.col("cum_total") == metrics["test_count"])) \
        .select("idx", "cum_pos", "cum_total").orderBy("idx").collect()
    curves = [{"FPR": 0.0, "TPR": 0.0, "Precision": 1.0}]
    for r in points:
        curves.append({
            "FPR": ratio(r["cum_total"] - r["cum_pos"], tn + fp),
            "TPR": ratio(r["cum_pos"], tp + fn),
            "Precision": ratio(r["cum_pos"], r["cum_total"]),
        })
    (out / "curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    write_rdd(predictions.orderBy("CUST_ID").rdd.map(lambda r: tab([
        r[0], int(r[1]), int(r[2])
    ])), out / "result3")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    predictions.unpersist()
    train.unpersist()
    test.unpersist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--finance", required=True)
    parser.add_argument("--output", default="output")
    parser.add_argument("--task", choices=["all", "rdd", "sql", "ml"], default="all")
    args = parser.parse_args()
    profile, finance = Path(args.profile).resolve(), Path(args.finance).resolve()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    spark = SparkSession.builder.appName("FBDP-Lab4").config("spark.sql.shuffle.partitions", "8").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        if args.task in ("all", "rdd"):
            run_rdd(spark, profile, finance, out)
        if args.task in ("all", "sql", "ml"):
            joined = load_tables(spark, profile, finance)
            if args.task in ("all", "sql"):
                run_sql(spark, out)
            if args.task in ("all", "ml"):
                run_ml(joined, out)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
