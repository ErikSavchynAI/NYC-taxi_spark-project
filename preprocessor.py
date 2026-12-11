import os
import logging
import matplotlib
matplotlib.use("Agg")  # Для коректної роботи всередині Docker без GUI
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.sql import DataFrame
import pyspark.sql.functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from clusterer import assign_location_clusters

logger = logging.getLogger(__name__)


def preprocess_data(df: DataFrame, dataset_name: str) -> DataFrame:
    for col_name in df.columns:
        df = df.withColumnRenamed(col_name, col_name.strip())

    cols_to_drop = ["store_and_fwd_flag"]
    df = df.drop(*[c for c in cols_to_drop if c in df.columns])

    df = df.dropDuplicates()

    if "trip_distance" in df.columns:
        df = df.filter(
            (F.col("trip_distance") > 0) &
            (F.col("trip_time_in_secs") > 0) &
            (F.col("trip_time_in_secs") < 18000) &
            (F.col("passenger_count") > 0)
        )

    if "total_amount" in df.columns:
        df = df.filter(F.col("total_amount") > 0)

    return df


def plot_correlation_heatmap(df: DataFrame, output_path: str = "data/regression/graphs/correlation_heatmap.png"):
    """
    Будує теплову карту кореляцій числових ознак відносно tip_amount на підвибірці даних.
    """
    logger.info("Побудова correlation heatmap...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    numeric_cols = [
        "tip_amount", "fare_amount", "trip_distance", "trip_time_in_secs",
        "passenger_count", "surcharge", "mta_tax", "tolls_amount",
        "pickup_hour", "pickup_dayofweek", "is_weekend", "pickup_zone", "dropoff_zone"
    ]
    existing_cols = [c for c in numeric_cols if c in df.columns]

    # Беремо 2% даних (~290 тис. рядків) для швидкого розрахунку кореляції в Pandas
    pdf = df.select(existing_cols).sample(withReplacement=False, fraction=0.02, seed=42).toPandas()
    corr_matrix = pdf.corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
    plt.title("Кореляційна матриця ознак відносно tip_amount")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Correlation heatmap збережено у {output_path}")


def preprocess_regression(df: DataFrame, build_heatmap: bool = True, n_clusters: int = 10) -> DataFrame:
    """
    Готує joined_df до тренування моделей регресії (y = tip_amount):
    - видаляє неінформативні ознаки та витоки даних (total_amount)
    - генерує часові ознаки
    - кластеризує координати у райони
    - кодує категоріальні ознаки та нормалізує числові
    """
    for col_name in df.columns:
        df = df.withColumnRenamed(col_name, col_name.strip())

    # Фільтруємо некоректні значення чайових
    df = df.filter(F.col("tip_amount") >= 0)

    # 1. Видаляємо ідентифікатори, невпливові колонки та total_amount (data leakage!)
    cols_to_drop = [
        "medallion",
        "hack_license",
        "vendor_id",
        "total_amount",
        "dropoff_datetime"  # Дублює pickup_datetime + trip_time_in_secs
    ]
    df = df.drop(*[c for c in cols_to_drop if c in df.columns])

    # 2. Витягуємо часові ознаки з pickup_datetime
    df = df.withColumn("pickup_hour", F.hour("pickup_datetime")) \
           .withColumn("pickup_dayofweek", F.dayofweek("pickup_datetime")) \
           .withColumn("is_weekend", F.when(F.col("pickup_dayofweek").isin([1, 7]), 1).otherwise(0)) \
           .drop("pickup_datetime")

    # 3. Кластеризація координат у n_clusters районів
    logger.info(f"Кластеризація координат у {n_clusters} районів...")
    df = assign_location_clusters(df, k=n_clusters, sample_fraction=0.05)

    # 4. Опційна побудова теплової карти кореляцій
    if build_heatmap:
        plot_correlation_heatmap(df)

    # 5. Побудова Spark ML Pipeline (One-Hot Encoding + StandardScaler)
    categorical_cols = ["payment_type", "rate_code", "pickup_zone", "dropoff_zone"]
    numeric_cols = [
        "passenger_count", "trip_time_in_secs", "trip_distance",
        "fare_amount", "surcharge", "mta_tax", "tolls_amount",
        "pickup_hour", "pickup_dayofweek", "is_weekend"
    ]

    stages = []
    encoded_cols = []

    for col_name in categorical_cols:
        indexer = StringIndexer(inputCol=col_name, outputCol=f"{col_name}_idx", handleInvalid="keep")
        encoder = OneHotEncoder(inputCol=f"{col_name}_idx", outputCol=f"{col_name}_ohe")
        stages += [indexer, encoder]
        encoded_cols.append(f"{col_name}_ohe")

    # Збираємо числові ознаки в один вектор для нормалізації
    num_assembler = VectorAssembler(inputCols=numeric_cols, outputCol="num_features_raw")
    scaler = StandardScaler(inputCol="num_features_raw", outputCol="num_features_scaled", withStd=True, withMean=True)
    stages += [num_assembler, scaler]

    # Об'єднуємо нормалізовані числові та закодовані категоріальні ознаки у фінальний вектор `features`
    final_assembler = VectorAssembler(
        inputCols=["num_features_scaled"] + encoded_cols,
        outputCol="features"
    )
    stages.append(final_assembler)

    logger.info("Запуск ML Pipeline (кодування категорій та нормалізація)...")
    pipeline = Pipeline(stages=stages)
    pipeline_model = pipeline.fit(df)
    ml_ready_df = pipeline_model.transform(df)

    # Повертаємо лише цільову змінну (label) та фінальний вектор ознак (features)
    return ml_ready_df.select(
        F.col("tip_amount").cast("double").alias("label"),
        F.col("features")
    )