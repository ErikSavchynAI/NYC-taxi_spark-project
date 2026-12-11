from pyspark.sql import DataFrame
import pyspark.sql.functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeans


def assign_location_clusters(df: DataFrame, k: int = 10, sample_fraction: float = 0.05) -> DataFrame:
    """
    Кластеризує координати посадки та висадки в k умовних районів (кластерів) за допомогою KMeans.
    """
    # 1. Фільтруємо явно помилкові координати поза межами регіону NYC
    df_valid_coords = df.filter(
        F.col("pickup_longitude").between(-74.3, -73.6) &
        F.col("pickup_latitude").between(40.4, 41.1) &
        F.col("dropoff_longitude").between(-74.3, -73.6) &
        F.col("dropoff_latitude").between(40.4, 41.1)
    )

    # 2. Готуємо асемблери для посадки та висадки
    pickup_assembler = VectorAssembler(
        inputCols=["pickup_longitude", "pickup_latitude"],
        outputCol="pickup_coords_vec"
    )
    dropoff_assembler = VectorAssembler(
        inputCols=["dropoff_longitude", "dropoff_latitude"],
        outputCol="dropoff_coords_vec"
    )

    df_vec = pickup_assembler.transform(df_valid_coords)
    df_vec = dropoff_assembler.transform(df_vec)

    # 3. Навчаємо KMeans на вибірці, щоб не перевантажувати пам'ять і CPU
    train_sample = df_vec.sample(withReplacement=False, fraction=sample_fraction, seed=42)

    kmeans_pickup = KMeans(featuresCol="pickup_coords_vec", predictionCol="pickup_zone", k=k, seed=42)
    model_pickup = kmeans_pickup.fit(train_sample)

    kmeans_dropoff = KMeans(featuresCol="dropoff_coords_vec", predictionCol="dropoff_zone", k=k, seed=42)
    model_dropoff = kmeans_dropoff.fit(train_sample)

    # 4. Присвоюємо кластери всьому датасету та видаляємо тимчасові колонки
    df_clustered = model_pickup.transform(df_vec)
    df_clustered = model_dropoff.transform(df_clustered)

    cols_to_drop = [
        "pickup_coords_vec", "dropoff_coords_vec",
        "pickup_longitude", "pickup_latitude",
        "dropoff_longitude", "dropoff_latitude"
    ]
    return df_clustered.drop(*cols_to_drop)