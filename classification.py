""" Класифікація: прогноз швидкості руху таксі (повільна / швидка поїздка).
12,4 миль/год - медіана
Запуск:  python classification.py
         python classification.py --sample-fraction 0.1
"""
import argparse
import csv
import logging
import os
import time
from math import tau
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier, GBTClassifier, LogisticRegression, RandomForestClassifier,
)
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator, ClusteringEvaluator, MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import OneHotEncoder, StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, SparkSession, functions as F

from extractor import get_trip_data_schema, load_data
from preprocessor import preprocess_data

PROJECT = Path(__file__).resolve().parent
TRIP_DIR = PROJECT / "data/raw/tripData2013/"
OUTPUT = PROJECT / "data/results/classification"
SEED = 42

TRAIN_END, VALIDATION_END = "2013-01-22", "2013-01-27"  # train 1–21, validation 22–26, test 27–31 січня
K_CANDIDATES = [10, 15, 20, 30, 40, 50]
NYC = {"lat": (40.49, 40.92), "lon": (-74.27, -73.68)}   # межі Нью-Йорка для очистки координат
MIDTOWN = (40.754, -73.984)
SMOOTHING = 30                                           # згладжування target encoding

NUMERIC_FEATURES = [
    "pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude",
    "straight_km", "pickup_km_to_midtown", "dropoff_km_to_midtown",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "is_weekend", "passenger_count",
    "pair_slow_share", "pair_hour_slow_share",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# Дані

def haversine_km(lat1, lon1, lat2, lon2):
    """Пряма відстань між двома точками на сфері, км."""
    dlat, dlon = F.radians(lat2 - lat1), F.radians(lon2 - lon1)
    a = F.sin(dlat / 2) ** 2 + F.cos(F.radians(lat1)) * F.cos(F.radians(lat2)) * F.sin(dlon / 2) ** 2
    return 2 * 6371 * F.asin(F.sqrt(a))


def load_trips(spark: SparkSession) -> DataFrame:
    # Очистка з етапу 2 (дублікати, нульові дистанції/час/пасажири), але координати залишаємо
    df = preprocess_data(load_data(spark, str(TRIP_DIR), get_trip_data_schema()), "Trip Data",
                         keep_coordinates=True)
    for p in ("pickup", "dropoff"):  # відкидаємо (0,0) та GPS-сміття поза містом
        df = df.filter(F.col(f"{p}_latitude").between(*NYC["lat"]) & F.col(f"{p}_longitude").between(*NYC["lon"]))

    lat1, lon1 = F.col("pickup_latitude"), F.col("pickup_longitude")
    lat2, lon2 = F.col("dropoff_latitude"), F.col("dropoff_longitude")
    mid_lat, mid_lon = F.lit(MIDTOWN[0]), F.lit(MIDTOWN[1])
    hour_angle = F.hour("pickup_datetime") * (tau / 24)
    weekday_angle = (F.dayofweek("pickup_datetime") - 1) * (tau / 7)
    return (
        df.withColumn("speed_mph", F.col("trip_distance") / (F.col("trip_time_in_secs") / 3600))
        .filter(F.col("speed_mph").between(0.5, 60))     # фізично неможливі поїздки
        .withColumn("straight_km", haversine_km(lat1, lon1, lat2, lon2))
        .filter(F.col("straight_km") > 0.1)              # посадка = висадка (скасовані поїздки)
        .withColumn("pickup_km_to_midtown", haversine_km(lat1, lon1, mid_lat, mid_lon))
        .withColumn("dropoff_km_to_midtown", haversine_km(lat2, lon2, mid_lat, mid_lon))
        .withColumn("hour", F.hour("pickup_datetime"))
        .withColumn("hour_sin", F.sin(hour_angle)).withColumn("hour_cos", F.cos(hour_angle))
        .withColumn("weekday_sin", F.sin(weekday_angle)).withColumn("weekday_cos", F.cos(weekday_angle))
        .withColumn("is_weekend", F.dayofweek("pickup_datetime").isin(1, 7).cast("double"))
        .withColumn("passenger_count", F.col("passenger_count").cast("double"))
        .withColumn("period", F.when(F.col("pickup_datetime") < TRAIN_END, "train")
                    .when(F.col("pickup_datetime") < VALIDATION_END, "validation").otherwise("test"))
        .select(*NUMERIC_FEATURES[:-2], "hour", "speed_mph", "period")
    )


# ---------------- 2. Райони (KMeans) ----------------

def points(df: DataFrame) -> DataFrame:
    """Точки посадки й висадки в одній таблиці — райони спільні для обох."""
    pick = df.select(F.col("pickup_latitude").alias("lat"), F.col("pickup_longitude").alias("lon"))
    drop = df.select(F.col("dropoff_latitude").alias("lat"), F.col("dropoff_longitude").alias("lon"))
    return pick.union(drop)


def fit_zones(train: DataFrame):
    """Підбір k за коефіцієнтом силуету (+ WSSSE для методу ліктя), потім KMeans на всіх точках train."""
    assembler = VectorAssembler(inputCols=["lat", "lon"], outputCol="coords")
    sample = assembler.transform(points(train).sample(fraction=0.05, seed=SEED).limit(200_000)).cache()
    rows = []
    for k in K_CANDIDATES:
        model = KMeans(k=k, seed=SEED, featuresCol="coords").fit(sample)
        silhouette = ClusteringEvaluator(featuresCol="coords").evaluate(model.transform(sample))
        rows.append({"k": k, "wssse": model.summary.trainingCost, "silhouette": silhouette})
        log.info(f"  k={k}: WSSSE={rows[-1]['wssse']:.3f}, silhouette={silhouette:.4f}")
    sample.unpersist()
    best_k = max(rows, key=lambda r: r["silhouette"])["k"]
    log.info(f"Обрано k={best_k} (найкращий силует)")
    model = KMeans(k=best_k, seed=SEED, featuresCol="coords").fit(assembler.transform(points(train)))
    return model, rows


def assign_zones(df: DataFrame, model) -> DataFrame:
    for p in ("pickup", "dropoff"):
        df = VectorAssembler(inputCols=[f"{p}_latitude", f"{p}_longitude"], outputCol="coords").transform(df)
        df = model.setPredictionCol(f"{p}_zone").transform(df).drop("coords")
    return df


# ---------------- 3. Target encoding ----------------

def add_target_encoding(train: DataFrame, dfs: list) -> list:
    """Частка повільних поїздок між парою районів (і в цю годину), порахована тільки на train."""
    pair = ["pickup_zone", "dropoff_zone"]
    overall = train.agg(F.avg("label")).first()[0]
    by_pair = train.groupBy(pair).agg(F.avg("label").alias("pair_slow_share"))
    by_hour = train.groupBy(*pair, "hour").agg(F.avg("label").alias("m"), F.count("*").alias("n"))
    return [
        df.join(F.broadcast(by_pair), pair, "left").fillna({"pair_slow_share": overall})
        .join(F.broadcast(by_hour), [*pair, "hour"], "left")
        # згладжування: рідкісні комбінації тягнемо до середнього по парі районів
        .withColumn("pair_hour_slow_share", F.coalesce(
            (F.col("m") * F.col("n") + F.col("pair_slow_share") * SMOOTHING) / (F.col("n") + SMOOTHING),
            F.col("pair_slow_share")))
        .drop("m", "n")
        for df in dfs
    ]


# ---------------- 4. Моделі та оцінка ----------------

def candidate_models():
    """(назва, фабрика моделі, параметр, сітка). Найкраще значення — за F1 на validation."""
    return [
        ("logistic_regression", lambda v: LogisticRegression(maxIter=100, regParam=v), "regParam", [0.0, 0.01]),
        ("decision_tree", lambda v: DecisionTreeClassifier(maxDepth=v, maxBins=64, seed=SEED), "maxDepth", [8, 12]),
        ("random_forest", lambda v: RandomForestClassifier(numTrees=40, maxDepth=v, maxBins=64,
                                                           subsamplingRate=0.5, seed=SEED), "maxDepth", [8, 12]),
        ("gradient_boosting", lambda v: GBTClassifier(maxIter=30, maxDepth=v, maxBins=64, seed=SEED),
         "maxDepth", [4, 6]),
    ]


def evaluate(pred: DataFrame, with_auc: bool = True) -> dict:
    """Accuracy + Precision/Recall/F1 для класу «повільна» (1) + ROC AUC."""
    ev = MulticlassClassificationEvaluator()
    return {
        "accuracy": ev.evaluate(pred, {ev.metricName: "accuracy"}),
        "precision": ev.evaluate(pred, {ev.metricName: "precisionByLabel", ev.metricLabel: 1.0}),
        "recall": ev.evaluate(pred, {ev.metricName: "recallByLabel", ev.metricLabel: 1.0}),
        "f1": ev.evaluate(pred, {ev.metricName: "fMeasureByLabel", ev.metricLabel: 1.0}),
        "roc_auc": BinaryClassificationEvaluator().evaluate(pred) if with_auc else 0.5,
    }


def train_and_compare(train, validation, test, feature_names):
    metrics, tuning, confusion, importances, loss = [], [], [], [], []
    for name, make, param, values in candidate_models():
        log.info(f"Навчання: {name}")
        best = None
        for value in values:
            start = time.time()
            model = make(value).fit(train)
            seconds = time.time() - start
            val = evaluate(model.transform(validation))
            tuning.append({"model": name, "parameter": param, "value": value, "fit_seconds": round(seconds, 1),
                           **{f"val_{k}": v for k, v in val.items()}})
            log.info(f"  {param}={value}: val acc={val['accuracy']:.4f} F1={val['f1']:.4f} ({seconds:.0f} с)")
            if best is None or val["f1"] > best[0]:
                best = (val["f1"], value, model, seconds)

        _, value, model, seconds = best
        pred = model.transform(test).cache()
        scores = evaluate(pred)
        train_acc = evaluate(model.transform(train), with_auc=False)["accuracy"]
        metrics.append({"model": name, "best_param": f"{param}={value}", "fit_seconds": round(seconds, 1),
                        "train_accuracy": train_acc, **scores})
        counts = {(int(r.label), int(r.prediction)): r["count"]
                  for r in pred.groupBy("label", "prediction").count().collect()}
        confusion.append({"model": name, "TN": counts.get((0, 0), 0), "FP": counts.get((0, 1), 0),
                          "FN": counts.get((1, 0), 0), "TP": counts.get((1, 1), 0)})
        pred.unpersist()
        log.info(f"  -> test acc={scores['accuracy']:.4f} F1={scores['f1']:.4f} AUC={scores['roc_auc']:.4f} "
                 f"(train acc={train_acc:.4f})")

        if hasattr(model, "featureImportances"):
            importances += [{"model": name, "feature": f, "importance": float(w)}
                            for f, w in zip(feature_names, model.featureImportances.toArray())]
        if name == "logistic_regression":
            loss = [{"iteration": i, "loss": v} for i, v in enumerate(model.summary.objectiveHistory)]
    return metrics, tuning, confusion, importances, loss


# ---------------- 5. Збереження та графіки ----------------

def write_csv(name: str, rows: list):
    if rows:
        with (OUTPUT / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_plot(fig, name: str):
    fig.tight_layout()
    fig.savefig(OUTPUT / name, dpi=150)
    plt.close(fig)


def make_plots(k_rows, best_k, map_rows, centers, metrics, importances, loss):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot([r["k"] for r in k_rows], [r["wssse"] for r in k_rows], marker="o")
    a1.set(title="Метод ліктя (WSSSE)", xlabel="k")
    a2.plot([r["k"] for r in k_rows], [r["silhouette"] for r in k_rows], marker="o", color="tab:orange")
    a2.axvline(best_k, color="gray", linestyle="--")
    a2.set(title=f"Коефіцієнт силуету (обрано k={best_k})", xlabel="k")
    save_plot(fig, "kmeans_k_selection.png")

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter([r.lon for r in map_rows], [r.lat for r in map_rows], c=[r.zone for r in map_rows],
               cmap="tab20", s=1, alpha=0.4)
    for i, (lat, lon) in enumerate(centers):
        ax.annotate(str(i), (lon, lat), weight="bold", ha="center")
    ax.set(title=f"Райони, знайдені KMeans (k={best_k})", xlabel="Довгота", ylabel="Широта")
    ax.set_aspect(1 / 0.76)  # поправка масштабу довготи на широті Нью-Йорка
    save_plot(fig, "zones_map.png")

    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / len(metrics)
    for i, row in enumerate(metrics):
        ax.bar([k + i * width for k in range(len(keys))], [row[k] for k in keys], width, label=row["model"])
    ax.set_xticks([k + width * (len(metrics) - 1) / 2 for k in range(len(keys))], keys)
    ax.set(ylim=(0, 1), title="Порівняння моделей на тестовій вибірці (27–31 січня)")
    ax.legend()
    save_plot(fig, "metrics_comparison.png")

    top = sorted((r for r in importances if r["model"] == "random_forest"), key=lambda r: r["importance"])[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([r["feature"] for r in top], [r["importance"] for r in top])
    ax.set_title("Важливість ознак (Random Forest, топ-15)")
    save_plot(fig, "feature_importance.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["iteration"] for r in loss], [r["loss"] for r in loss])
    ax.set(title="Збіжність логістичної регресії", xlabel="Ітерація", ylabel="Log-loss")
    save_plot(fig, "logistic_regression_loss.png")


# ---------------- 6. Головна функція ----------------

def main():
    parser = argparse.ArgumentParser(description="Прогноз швидкості руху таксі (повільна/швидка поїздка)")
    parser.add_argument("--sample-fraction", type=float, default=1.0, help="Частка поїздок (напр. 0.1)")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (SparkSession.builder.appName("NYC_Taxi_Speed_Classification").master("local[*]")
             .config("spark.driver.memory", "6g").config("spark.sql.shuffle.partitions", "64")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        log.info("Завантаження та очистка...")
        data = load_trips(spark)
        if args.sample_fraction < 1.0:
            data = data.sample(fraction=args.sample_fraction, seed=SEED)
        data = data.persist(StorageLevel.MEMORY_AND_DISK)
        raw_train = data.filter(F.col("period") == "train")

        log.info(f"Підбір кількості районів серед {K_CANDIDATES}...")
        zones, k_rows = fit_zones(raw_train)
        centers = zones.clusterCenters()

        # Мітка: швидкість нижча за медіану train -> «повільна» (1)
        median = round(raw_train.approxQuantile("speed_mph", [0.5], 0.001)[0], 2)
        log.info(f"Медіана швидкості (train): {median} миль/год")
        labeled = assign_zones(data, zones).withColumn("label", (F.col("speed_mph") < median).cast("double"))
        splits = [labeled.filter(F.col("period") == p) for p in ("train", "validation", "test")]
        splits = add_target_encoding(splits[0], splits)

        # Один вектор ознак для всіх моделей: числові + one-hot районів посадки й висадки
        features = Pipeline(stages=[
            OneHotEncoder(inputCols=["pickup_zone", "dropoff_zone"],
                          outputCols=["pickup_zone_ohe", "dropoff_zone_ohe"]),
            VectorAssembler(inputCols=NUMERIC_FEATURES + ["pickup_zone_ohe", "dropoff_zone_ohe"], outputCol="raw"),
            StandardScaler(inputCol="raw", outputCol="features"),
        ]).fit(splits[0])
        train, validation, test = (features.transform(df).select("raw", "features", "label")
                                   .persist(StorageLevel.MEMORY_AND_DISK) for df in splits)
        attrs = train.schema["raw"].metadata["ml_attr"]["attrs"]
        feature_names = [n for _, n in sorted((a["idx"], a["name"]) for g in attrs.values() for a in g)]

        sizes = {name: df.count() for name, df in (("train", train), ("validation", validation), ("test", test))}
        slow_share = train.agg(F.avg("label")).first()[0]
        log.info(f"Розміри: {sizes}; частка «повільних» у train: {slow_share:.3f}")

        map_points = points(raw_train).sample(fraction=0.01, seed=SEED).limit(60_000)
        map_rows = (zones.setPredictionCol("zone")
                    .transform(VectorAssembler(inputCols=["lat", "lon"], outputCol="coords").transform(map_points))
                    .select("lat", "lon", "zone").collect())
        data.unpersist()

        metrics, tuning, confusion, importances, loss = train_and_compare(train, validation, test, feature_names)
        majority = float(slow_share >= 0.5)  # baseline: завжди найчастіший клас train
        baseline = evaluate(test.withColumn("prediction", F.lit(majority)), with_auc=False)
        metrics.insert(0, {"model": "baseline_majority", "best_param": "-", "fit_seconds": 0,
                           "train_accuracy": "", **baseline})

        write_csv("dataset_summary.csv", [{**sizes, "median_speed_mph": median, "train_slow_share": slow_share,
                                           "num_zones": len(centers), "sample_fraction": args.sample_fraction}])
        write_csv("kmeans_k_selection.csv", k_rows)
        write_csv("zones.csv", [{"zone": i, "center_lat": c[0], "center_lon": c[1]} for i, c in enumerate(centers)])
        write_csv("metrics.csv", metrics)
        write_csv("tuning.csv", tuning)
        write_csv("confusion_matrix.csv", confusion)
        write_csv("feature_importance.csv", importances)
        write_csv("logistic_regression_loss.csv", loss)
        make_plots(k_rows, len(centers), map_rows, centers, metrics, importances, loss)

        print(f"\nРайонів: {len(centers)}; «повільна» = швидкість < {median} миль/год")
        print("Результати на тесті (27–31 січня):")
        for r in metrics:
            print(f"  {r['model']:<20} acc={r['accuracy']:.4f} prec={r['precision']:.4f} rec={r['recall']:.4f} "
                  f"F1={r['f1']:.4f} AUC={r['roc_auc']:.4f}")
        print(f"Файли збережено в {OUTPUT}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
