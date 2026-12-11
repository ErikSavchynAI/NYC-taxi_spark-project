import os
import time
import logging
import contextlib
from tqdm import tqdm
from pyspark.sql import SparkSession
from extractor import get_trip_data_schema, get_fare_data_schema, load_data
from preprocessor_regression import preprocess_data, preprocess_regression
from helpers import save_result, execute_and_log
from regression import train_and_evaluate_models
import transformations as T

if os.name == "nt":
    os.environ["HADOOP_HOME"] = "C:\\hadoop"
    os.environ["HADOOP_USER_NAME"] = "Gil"
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def main():
    spark = SparkSession.builder \
        .appName("NYC_Taxi_2013_ETL") \
        .master("local[*]") \
        .config("spark.driver.memory", "6g") \
        .config("spark.sql.shuffle.partitions", "128") \
        .config("spark.memory.fraction", "0.6") \
        .config("spark.sql.files.maxPartitionBytes", "67108864") \
        .config("spark.ui.showConsoleProgress", "true") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")

    logger.info("Зчитування даних...")
    trip_df = load_data(spark, "data/raw/tripData2013/", get_trip_data_schema())
    fare_df = load_data(spark, "data/raw/faredata2013/", get_fare_data_schema())

    logger.info("Попередня обробка...")
    trip_df_cleaned = preprocess_data(trip_df, "Trip Data")
    fare_df_cleaned = preprocess_data(fare_df, "Fare Data")

    joined_df = T.get_joined(trip_df_cleaned, fare_df_cleaned)
    joined_df.cache()
    joined_df.count()

    queries = [
        ("erik_q1", "Erik: Завантажені години вихідних", T.erik_q1(joined_df), True),
        ("erik_q2", "Erik: Вартість від пасажирів", T.erik_q2(joined_df), True),
        ("erik_q3", "Erik: Топ 3 довгі поїздки за днями", T.erik_q3(joined_df), False),
        ("erik_q4", "Erik: Відхилення часу від середнього", T.erik_q4(joined_df), False),
        ("erik_q5", "Erik: Чайові > Тариф", T.erik_q5(joined_df), False),
        ("erik_q6", "Erik: Макс дохід провайдера по годинах", T.erik_q6(joined_df), True),

        ("denys_q1", "Denys: Дохід та чайові за типом оплати", T.denys_q1(joined_df), True),
        ("denys_q2", "Denys: Топ 10 водіїв без чайових", T.denys_q2(joined_df), True),
        ("denys_q3", "Denys: Вартість милі (>5 миль)", T.denys_q3(joined_df), True),
        ("denys_q4", "Denys: Накопичувальний заробіток", T.denys_q4(joined_df), True),
        ("denys_q5", "Denys: Аномалії (<1 милі, >$50)", T.denys_q5(joined_df), False),
        ("denys_q6", "Denys: Динаміка середнього чеку", T.denys_q6(joined_df), True),

        ("mark_q1", "Markiyan: Чайові (Платні vs Безкоштовні)", T.mark_q1(joined_df), True),
        ("mark_q2", "Markiyan: Топ 10 найшвидших (>15 хв)", T.mark_q2(joined_df), False),
        ("mark_q3", "Markiyan: Категорії дистанції", T.mark_q3(joined_df), True),
        ("mark_q4", "Markiyan: Макс вартість за категорією", T.mark_q4(joined_df), False),
        ("mark_q5", "Markiyan: Затори (>1.5 год, <2 милі)", T.mark_q5(joined_df), False),
        ("mark_q6", "Markiyan: Ранжування днів за оплатою карткою", T.mark_q6(joined_df), True),

        ("sanya_q1", "Sanya: Авто >30 поїздок", T.sanya_q1(joined_df), True),
        ("sanya_q2", "Sanya: Топ 3 поїздки для топ 5 водіїв", T.sanya_q2(joined_df), False),
        ("sanya_q3", "Sanya: Збори > 30% тарифу", T.sanya_q3(joined_df), False),
        ("sanya_q4", "Sanya: Ковзне середнє поїздок (3 год)", T.sanya_q4(joined_df), True),
        ("sanya_q5", "Sanya: Водії на різних авто в один день", T.sanya_q5(joined_df), False),
        ("sanya_q6", "Sanya: Безперервне зростання заробітку 3 дні", T.sanya_q6(joined_df), False)
    ]

    #logger.info("Виконання 24 трансформацій...")
    #for name, desc, df, vis in tqdm(queries, desc="Прогрес", unit="запит"):
    #    elapsed = execute_and_log(name, desc, df, vis)
    #    logger.info(f"Завершено: {desc} | {elapsed:.2f} с")

    logger.info("Підготовка ознак для моделей регресії (y = tip_amount)...")
    ml_data_path = "data/regression/ml_data.parquet"

    # Якщо підготовлені вектори вже збережені на диск — пропускаємо важкий препроцесинг
    if not os.path.exists(ml_data_path):
        ml_df = preprocess_regression(joined_df, build_heatmap=True, n_clusters=10)
        logger.info(f"Збереження підготовлених ознак у {ml_data_path}...")
        ml_df.write.mode("overwrite").parquet(ml_data_path)

    joined_df.unpersist()

    # Читаємо готовий Parquet (легкий для пам'яті, без повторного обчислення Join і KMeans)
    ml_df = spark.read.parquet(ml_data_path)
    train_df, test_df = ml_df.randomSplit([0.8, 0.2], seed=42)

    logger.info("Запуск тренування та оцінки моделей...")
    metrics_df = train_and_evaluate_models(train_df, test_df, tree_sample_fraction=0.10)
    print("\n--- Підсумкова таблиця оцінки моделей ---")
    print(metrics_df.to_string(index=False))

    spark.stop()

    train_df.unpersist()
    test_df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
