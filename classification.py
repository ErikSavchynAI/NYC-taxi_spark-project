import argparse
import csv
import os
from math import tau
from pathlib import Path

from pyspark.ml.classification import DecisionTreeClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession, Window, functions as F

from extractor import get_trip_data_schema, load_data


PROJECT = Path(__file__).resolve().parent
TRIP_FILE = PROJECT / "data/raw/tripData2013/trip_data_1.csv"
DEFAULT_OUTPUT = PROJECT / "data/results/classification"
TRAIN_END = "2013-01-22"
VALIDATION_END = "2013-01-27"
LAGS = {"previous_hour": 1, "previous_day": 24, "previous_week": 168}


def hourly_pickups(spark):
    trips = load_data(spark, str(TRIP_FILE), get_trip_data_schema())
    counts = (
        trips.filter((F.col("pickup_datetime") >= "2013-01-01") & (F.col("pickup_datetime") < "2013-02-01"))
        .groupBy(F.date_trunc("hour", "pickup_datetime").alias("hour_start"))
        .agg(F.count("*").alias("pickup_count"))
    )
    calendar = spark.sql("""
        SELECT explode(sequence(
            TIMESTAMP '2013-01-01 00:00:00', TIMESTAMP '2013-01-31 23:00:00', INTERVAL 1 HOUR
        )) AS hour_start
    """)
    return calendar.join(counts, "hour_start", "left").fillna(0, subset=["pickup_count"])


def prepare_features(hourly, threshold):
    hours = Window.orderBy("hour_start")
    table = hourly.withColumn("high_demand", (F.col("pickup_count") >= threshold).cast("int"))
    for name, lag in LAGS.items():
        table = table.withColumn(name, F.lag("pickup_count", lag).over(hours))

    hour_angle = F.hour("hour_start") * (tau / 24)
    weekday_angle = (F.dayofweek("hour_start") - 1) * (tau / 7)
    table = (
        table.withColumn("hour_sin", F.sin(hour_angle))
        .withColumn("hour_cos", F.cos(hour_angle))
        .withColumn("weekday_sin", F.sin(weekday_angle))
        .withColumn("weekday_cos", F.cos(weekday_angle))
        .withColumn("period", F.when(F.col("hour_start") < TRAIN_END, "train")
                    .when(F.col("hour_start") < VALIDATION_END, "validation")
                    .otherwise("test"))
    )
    # The first week has no same-hour observation from the previous week.
    assembler = VectorAssembler(
        inputCols=["hour_sin", "hour_cos", "weekday_sin", "weekday_cos", *LAGS],
        outputCol="features",
    )
    return table, assembler.transform(table.dropna(subset=list(LAGS)))


def scores(predictions):
    labels = [(row.high_demand, int(row.prediction)) for row in predictions]
    true_positive = sum(actual == predicted == 1 for actual, predicted in labels)
    positives = sum(actual for actual, _ in labels)
    predicted_positives = sum(predicted for _, predicted in labels)
    return {
        "accuracy": sum(actual == predicted for actual, predicted in labels) / len(labels),
        "precision": true_positive / predicted_positives if predicted_positives else 0.0,
        "recall": true_positive / positives if positives else 0.0,
        "f1": 2 * true_positive / (positives + predicted_positives) if positives + predicted_positives else 0.0,
    }


def prediction_rows(frame):
    return frame.select(
        F.date_format("hour_start", "yyyy-MM-dd HH:mm").alias("hour_start"),
        "pickup_count", "high_demand", "prediction",
    ).orderBy("hour_start").collect()


def compare_models(features):
    train = features.filter(F.col("period") == "train")
    validation = features.filter(F.col("period") == "validation")
    test = features.filter(F.col("period") == "test")
    models = [
        ("logistic_regression", LogisticRegression(labelCol="high_demand", maxIter=30), "regParam", [0.01, 0.1]),
        ("decision_tree", DecisionTreeClassifier(labelCol="high_demand", seed=42), "maxDepth", [3, 5]),
        ("random_forest", RandomForestClassifier(labelCol="high_demand", numTrees=30, seed=42), "maxDepth", [3, 5]),
    ]
    metrics, predictions = [], []
    for name, estimator, parameter, values in models:
        candidates = []
        for value in values:
            model = estimator.fit(train, {estimator.getParam(parameter): value})
            validation_scores = scores(prediction_rows(model.transform(validation)))
            candidates.append((validation_scores, value, model))
        validation_scores, value, model = max(candidates, key=lambda candidate: candidate[0]["f1"])
        rows = prediction_rows(model.transform(test))
        settings = {"model": name, "parameter": parameter, "value": value}
        metrics.append({**settings, "period": "validation", **validation_scores})
        metrics.append({**settings, "period": "test", **scores(rows)})
        predictions.extend({"model": name, **row.asDict()} for row in rows)
    return metrics, predictions


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Classify hourly yellow taxi demand in NYC for January 2013")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (
        SparkSession.builder.appName("NYC_Taxi_Hourly_Demand")
        .master("local[4]")
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        hourly = hourly_pickups(spark).cache()
        threshold = hourly.filter(F.col("hour_start") < TRAIN_END).select(
            F.ceil(F.percentile("pickup_count", 0.75)).alias("threshold")
        ).first().threshold
        if threshold <= 0:
            raise ValueError("The training period does not contain enough January pickups to set a threshold.")
        table, features = prepare_features(hourly, threshold)
        metrics, predictions = compare_models(features.cache())
        hourly_rows = table.select(
            F.date_format("hour_start", "yyyy-MM-dd HH:mm").alias("hour_start"),
            "pickup_count", "high_demand", "period", *LAGS, F.lit(threshold).alias("threshold"),
        ).orderBy("hour_start").collect()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.output_dir / "hourly_demand.csv", [row.asDict() for row in hourly_rows])
        write_csv(args.output_dir / "metrics.csv", metrics)
        write_csv(args.output_dir / "predictions.csv", predictions)
        print(f"High demand threshold: {threshold} pickups/hour")
        for result in metrics:
            print(f"{result['model']} [{result['period']}]: "
                  f"accuracy={result['accuracy']:.3f}, precision={result['precision']:.3f}, "
                  f"recall={result['recall']:.3f}, F1={result['f1']:.3f}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
