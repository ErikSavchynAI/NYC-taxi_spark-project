import os
import time
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark import StorageLevel
from pyspark.sql import DataFrame
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

logger = logging.getLogger(__name__)


def _extract_feature_names(df: DataFrame, features_col: str = "features") -> list[str]:
    """Дістає реальні назви ознак із метаданих вектора features після VectorAssembler."""
    attrs = df.schema[features_col].metadata.get("ml_attr", {}).get("attrs", {})
    feature_map = {}
    for attr_type in ["numeric", "binary", "nominal"]:
        for attr in attrs.get(attr_type, []):
            feature_map[attr["idx"]] = attr["name"]

    if not feature_map:
        num_features = len(df.first()[features_col])
        return [f"feature_{i}" for i in range(num_features)]

    return [feature_map.get(i, f"feature_{i}") for i in range(max(feature_map.keys()) + 1)]


def _evaluate_model(model, train_df: DataFrame, test_df: DataFrame, model_name: str, train_time: float) -> dict:
    """Обчислює RMSE та R2 для навчальної та тестової вибірок."""
    evaluator_rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
    evaluator_r2 = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2")

    train_preds = model.transform(train_df)
    test_preds = model.transform(test_df)

    train_rmse = evaluator_rmse.evaluate(train_preds)
    test_rmse = evaluator_rmse.evaluate(test_preds)
    train_r2 = evaluator_r2.evaluate(train_preds)
    test_r2 = evaluator_r2.evaluate(test_preds)

    logger.info(
        f"[{model_name}] Час: {train_time:.1f}с | "
        f"Train RMSE: {train_rmse:.4f}, R²: {train_r2:.4f} | "
        f"Test RMSE: {test_rmse:.4f}, R²: {test_r2:.4f}"
    )

    return {
        "Model": model_name,
        "Train_Time_Sec": round(train_time, 2),
        "Train_RMSE": round(train_rmse, 4),
        "Test_RMSE": round(test_rmse, 4),
        "Train_R2": round(train_r2, 4),
        "Test_R2": round(test_r2, 4),
    }


def _plot_metrics_comparison(metrics_df: pd.DataFrame, graphs_dir: str):
    """Будує порівняльний графік RMSE та R² для Train та Test по всіх моделях."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    rmse_melted = metrics_df.melt(
        id_vars="Model", value_vars=["Train_RMSE", "Test_RMSE"],
        var_name="Dataset", value_name="RMSE"
    )
    rmse_melted["Dataset"] = rmse_melted["Dataset"].str.replace("_RMSE", "")
    sns.barplot(data=rmse_melted, x="Model", y="RMSE", hue="Dataset", ax=axes[0], palette="Blues_d")
    axes[0].set_title("Порівняння RMSE (менше = краще)")
    axes[0].set_ylabel("RMSE ($)")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=3)

    r2_melted = metrics_df.melt(
        id_vars="Model", value_vars=["Train_R2", "Test_R2"],
        var_name="Dataset", value_name="R2"
    )
    r2_melted["Dataset"] = r2_melted["Dataset"].str.replace("_R2", "")
    sns.barplot(data=r2_melted, x="Model", y="R2", hue="Dataset", ax=axes[1], palette="Greens_d")
    axes[1].set_title("Порівняння R² Score (більше = краще)")
    axes[1].set_ylabel("R²")
    axes[1].set_ylim(0, 1.05)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", padding=3)

    plt.suptitle("Оцінка моделей регресії на Train та Test вибірках", fontsize=14, fontweight="bold")
    plt.tight_layout()
    output_path = os.path.join(graphs_dir, "train_test_metrics_comparison.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Порівняльний графік метрик збережено у {output_path}")


def _plot_feature_importances(importances_dict: dict[str, np.ndarray], feature_names: list[str], graphs_dir: str, top_n: int = 15):
    """Візуалізує Топ-N найважливіших ознак для кожної моделі."""
    n_models = len(importances_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 7))
    if n_models == 1:
        axes = [axes]

    for ax, (model_name, raw_imp) in zip(axes, importances_dict.items()):
        imp_values = np.zeros(len(feature_names))
        length = min(len(raw_imp), len(feature_names))
        imp_values[:length] = raw_imp[:length]

        imp_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": imp_values
        }).sort_values(by="Importance", ascending=False).head(top_n)

        sns.barplot(data=imp_df, x="Importance", y="Feature", ax=ax, palette="viridis")
        ax.set_title(f"Топ-{top_n} ознак: {model_name}")
        ax.set_xlabel("Важливість (нормалізована / |коеф.|)")
        ax.set_ylabel("")

    plt.suptitle("Важливість ознак при прогнозуванні tip_amount", fontsize=14, fontweight="bold")
    plt.tight_layout()
    output_path = os.path.join(graphs_dir, "feature_importance_comparison.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Графік важливості ознак збережено у {output_path}")


def train_and_evaluate_models(
    train_df: DataFrame,
    test_df: DataFrame,
    tree_sample_fraction: float = 0.10,
    skip_lr: bool = True,
    skip_rf: bool = True
) -> pd.DataFrame:
    """
    Тренує моделі регресії. Якщо skip_lr / skip_rf = True, підтягує вже пораховані
    метрики з попереднього запуску і дораховує тільки GBTRegressor.
    """
    graphs_dir = "data/regression/graphs"
    eval_dir = "data/regression/evaluations"
    os.makedirs(graphs_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    feature_names = _extract_feature_names(train_df)
    results = []
    importances = {}

    # Вже отримані метрики з твого попереднього логу, щоб не витрачати час на повторний прогін
    cached_metrics = {
        "LinearRegression": {
            "Model": "LinearRegression",
            "Train_Time_Sec": 49.9,
            "Train_RMSE": 1.2459,
            "Test_RMSE": 1.2482,
            "Train_R2": 0.6011,
            "Test_R2": 0.6004,
        },
        "RandomForest": {
            "Model": "RandomForest",
            "Train_Time_Sec": 19.6,
            "Train_RMSE": 0.9798,
            "Test_RMSE": 0.9836,
            "Train_R2": 0.7533,
            "Test_R2": 0.7519,
        }
    }

    # --- 1. LINEAR REGRESSION ---
    if skip_lr:
        logger.info("Пропускаємо LinearRegression (використовуємо збережені метрики з попереднього запуску)...")
        results.append(cached_metrics["LinearRegression"])
    else:
        logger.info("Тренування моделі 1/3: LinearRegression...")
        t0 = time.time()
        lr = LinearRegression(featuresCol="features", labelCol="label", maxIter=30, regParam=0.01)
        lr_model = lr.fit(train_df)
        results.append(_evaluate_model(lr_model, train_df, test_df, "LinearRegression", time.time() - t0))
        lr_coefs = np.abs(lr_model.coefficients.toArray())
        importances["LinearRegression"] = lr_coefs / (np.sum(lr_coefs) + 1e-9)

    # Формуємо підвибірку для дерев (потрібна для RF або GBT)
    if not skip_rf or True:
        logger.info(f"Формування підвибірки ({int(tree_sample_fraction * 100)}%) для дерев рішень...")
        tree_train_df = train_df.sample(withReplacement=False, fraction=tree_sample_fraction, seed=42)
        tree_train_df.persist(StorageLevel.MEMORY_AND_DISK)
        tree_train_df.count()

    # --- 2. RANDOM FOREST REGRESSOR ---
    if skip_rf:
        logger.info("Пропускаємо RandomForest (використовуємо збережені метрики з попереднього запуску)...")
        results.append(cached_metrics["RandomForest"])
    else:
        logger.info("Тренування моделі 2/3: RandomForestRegressor...")
        t0 = time.time()
        rf = RandomForestRegressor(
            featuresCol="features",
            labelCol="label",
            numTrees=25,
            maxDepth=7,
            seed=42
        )
        rf_model = rf.fit(tree_train_df)
        results.append(_evaluate_model(rf_model, train_df, test_df, "RandomForest", time.time() - t0))
        importances["RandomForest"] = rf_model.featureImportances.toArray()

    # --- 3. GRADIENT-BOOSTED TREES (GBTRegressor — нативна альтернатива XGBoost у PySpark) ---
    logger.info("Тренування моделі 3/3: GBTRegressor (Gradient Boosted Trees)...")
    t0 = time.time()
    gbt = GBTRegressor(
        featuresCol="features",
        labelCol="label",
        maxIter=30,
        maxDepth=6,
        stepSize=0.1,
        seed=42
    )
    gbt_model = gbt.fit(tree_train_df)
    results.append(_evaluate_model(gbt_model, train_df, test_df, "GBTRegressor", time.time() - t0))
    importances["GBTRegressor"] = gbt_model.featureImportances.toArray()

    tree_train_df.unpersist()

    # --- ЗБЕРЕЖЕННЯ ТАБЛИЦІ ОЦІНОК ТА ГРАФІКІВ ---
    metrics_df = pd.DataFrame(results)
    csv_path = os.path.join(eval_dir, "metrics_comparison.csv")
    metrics_df.to_csv(csv_path, index=False)
    logger.info(f"Таблицю оцінки моделей збережено у {csv_path}")

    imp_table = pd.DataFrame({"Feature": feature_names})
    for m_name, imp_arr in importances.items():
        padded = np.zeros(len(feature_names))
        padded[:min(len(imp_arr), len(feature_names))] = imp_arr[:len(feature_names)]
        imp_table[f"{m_name}_Importance"] = np.round(padded, 5)
    imp_table.to_csv(os.path.join(eval_dir, "feature_importances.csv"), index=False)

    _plot_metrics_comparison(metrics_df, graphs_dir)
    _plot_feature_importances(importances, feature_names, graphs_dir, top_n=15)

    return metrics_df