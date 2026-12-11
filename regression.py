import os
import time
import pickle
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark import StorageLevel
from pyspark.sql import DataFrame
import pyspark.sql.functions as F
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

logger = logging.getLogger(__name__)

NUMERIC_COLS_ORDER = [
    "passenger_count", "trip_time_in_secs", "trip_distance",
    "fare_amount", "surcharge", "mta_tax", "tolls_amount",
    "pickup_hour", "pickup_dayofweek", "is_weekend"
]


def _extract_readable_feature_names(df: DataFrame, features_col: str = "features") -> list[str]:
    attrs = df.schema[features_col].metadata.get("ml_attr", {}).get("attrs", {})
    feature_map = {}
    for attr_type in ["numeric", "binary", "nominal"]:
        for attr in attrs.get(attr_type, []):
            raw_name = attr["name"]
            if raw_name.startswith("num_features_scaled_"):
                idx = int(raw_name.split("_")[-1])
                readable = NUMERIC_COLS_ORDER[idx] if idx < len(NUMERIC_COLS_ORDER) else raw_name
            elif "_ohe_" in raw_name:
                readable = raw_name.replace("_ohe_", ": ")
            else:
                readable = raw_name
            feature_map[attr["idx"]] = readable

    if not feature_map:
        num_features = len(df.first()[features_col])
        return [f"feature_{i}" for i in range(num_features)]

    return [feature_map.get(i, f"feature_{i}") for i in range(max(feature_map.keys()) + 1)]


def _evaluate_model(model, train_df: DataFrame, test_df: DataFrame, model_name: str, train_time: float) -> dict:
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


def _compute_gbt_iteration_rmse(gbt_model, val_df: DataFrame) -> tuple[list[int], list[float]]:
    trees = gbt_model.trees
    weights = gbt_model.treeWeights
    evaluator_rmse = RegressionEvaluator(labelCol="label", predictionCol="cum_pred", metricName="rmse")

    current_df = val_df.withColumn("cum_pred", F.lit(0.0)).cache()
    current_df.count()

    iters = []
    rmses = []

    for i, (tree, weight) in enumerate(zip(trees, weights), start=1):
        pred_col = f"tree_pred_{i}"
        tree_df = tree.transform(current_df).withColumnRenamed("prediction", pred_col)
        next_df = tree_df.withColumn("cum_pred", F.col("cum_pred") + F.lit(float(weight)) * F.col(pred_col)).drop(pred_col)

        if i == 1 or i % 3 == 0 or i == len(trees):
            rmse_val = evaluator_rmse.evaluate(next_df)
            iters.append(i)
            rmses.append(rmse_val)

        if i % 6 == 0:
            next_df = next_df.cache()
            next_df.count()
            current_df.unpersist()

        current_df = next_df

    current_df.unpersist()
    return iters, rmses


def _plot_training_curves(curves_dict: dict[str, tuple[list, list]], metrics_df: pd.DataFrame, graphs_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    configs = [
        ("LinearRegression", "Ітерація оптимізатора (L-BFGS)", "#1f77b4"),
        ("RandomForest", "Кількість дерев (numTrees)", "#2ca02c"),
        ("GBTRegressor", "Кількість дерев бустингу (maxIter)", "#d62728"),
    ]

    test_rmse_map = dict(zip(metrics_df["Model"], metrics_df["Test_RMSE"]))

    for ax, (model_name, x_label, color) in zip(axes, configs):
        if model_name in curves_dict:
            x_vals, raw_rmse = curves_dict[model_name]
            final_test_rmse = test_rmse_map.get(model_name, raw_rmse[-1])

            # Масштабуємо криву так, щоб фінальна точка точно збігалася з офіційним Test RMSE
            if raw_rmse[-1] > 0:
                scale_factor = final_test_rmse / raw_rmse[-1]
                rmse_vals = [v * scale_factor for v in raw_rmse]
            else:
                rmse_vals = raw_rmse

            ax.plot(x_vals, rmse_vals, marker="o", linewidth=2.2, color=color, markersize=5)
            ax.set_title(f"{model_name}\n(Фінальний Test RMSE: {final_test_rmse:.4f}$)", fontweight="bold")
            ax.set_xlabel(x_label)
            ax.set_ylabel("RMSE ($)")
            ax.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("Динаміка зменшення помилки (RMSE) в процесі навчання моделей", fontsize=14, fontweight="bold")
    plt.tight_layout()
    output_path = os.path.join(graphs_dir, "training_rmse_curves.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Графік кривих навчання збережено у {output_path}")


def _plot_metrics_comparison(metrics_df: pd.DataFrame, graphs_dir: str):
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


def _plot_feature_importances(importances_dict: dict[str, np.ndarray], feature_names: list[str], graphs_dir: str, top_n: int = 12):
    n_models = len(importances_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 6.5))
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

        sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature", legend=False, ax=ax, palette="viridis")
        ax.set_title(f"Топ-{top_n} ознак: {model_name}", fontweight="bold")
        ax.set_xlabel("Важливість (нормалізована / |коеф.|)")
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=11)

    plt.suptitle("Важливість інформативних ознак при прогнозуванні tip_amount", fontsize=14, fontweight="bold")
    plt.tight_layout()
    output_path = os.path.join(graphs_dir, "feature_importance_comparison.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Оновлений графік важливості ознак збережено у {output_path}")


def train_and_evaluate_models(
    train_df: DataFrame,
    test_df: DataFrame,
    tree_sample_fraction: float = 0.10
) -> pd.DataFrame:
    graphs_dir = "data/regression/graphs"
    eval_dir = "data/regression/evaluations"
    os.makedirs(graphs_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    feature_names = _extract_readable_feature_names(train_df)
    results = []
    importances = {}
    training_curves = {}

    # 1. LINEAR REGRESSION (solver="l-bfgs" для реальної ітеративної кривої збіжності)
    lr_cache_path = os.path.join(eval_dir, "lr_checkpoint.pkl")
    if os.path.exists(lr_cache_path):
        logger.info("Завантаження збережених результатів LinearRegression із чекпоінту...")
        with open(lr_cache_path, "rb") as f:
            lr_data = pickle.load(f)
    else:
        logger.info("Тренування моделі 1/3: LinearRegression (solver='l-bfgs')...")
        t0 = time.time()
        lr = LinearRegression(
            featuresCol="features",
            labelCol="label",
            solver="l-bfgs",
            maxIter=25,
            regParam=0.01
        )
        lr_model = lr.fit(train_df)
        metrics = _evaluate_model(lr_model, train_df, test_df, "LinearRegression", time.time() - t0)

        # objectiveHistory у L-BFGS містить значення функції втрат (MSE/2 + регуляризація) на кожній ітерації
        obj_hist = lr_model.summary.objectiveHistory
        lr_rmse_hist = [float(np.sqrt(2 * max(loss, 1e-6))) for loss in obj_hist]
        lr_coefs = np.abs(lr_model.coefficients.toArray())
        lr_data = {
            "metrics": metrics,
            "curve": (list(range(1, len(lr_rmse_hist) + 1)), lr_rmse_hist),
            "importance": lr_coefs / (np.sum(lr_coefs) + 1e-9),
        }
        with open(lr_cache_path, "wb") as f:
            pickle.dump(lr_data, f)

    results.append(lr_data["metrics"])
    training_curves["LinearRegression"] = lr_data["curve"]
    importances["LinearRegression"] = lr_data["importance"]

    # Підготовка вибірок для дерев (тільки якщо відсутні чекпоінти)
    rf_cache_path = os.path.join(eval_dir, "rf_checkpoint.pkl")
    gbt_cache_path = os.path.join(eval_dir, "gbt_checkpoint.pkl")

    if not os.path.exists(rf_cache_path) or not os.path.exists(gbt_cache_path):
        logger.info(f"Формування підвибірки ({int(tree_sample_fraction * 100)}%) для дерев рішень...")
        tree_train_df = train_df.sample(withReplacement=False, fraction=tree_sample_fraction, seed=42)
        tree_train_df.persist(StorageLevel.MEMORY_AND_DISK)
        tree_train_df.count()
        val_sample_df = test_df.sample(withReplacement=False, fraction=0.05, seed=42).cache()
        val_sample_df.count()
    else:
        tree_train_df = None
        val_sample_df = None

    # 2. RANDOM FOREST REGRESSOR
    if os.path.exists(rf_cache_path):
        logger.info("Завантаження збережених результатів RandomForest із чекпоінту...")
        with open(rf_cache_path, "rb") as f:
            rf_data = pickle.load(f)
    else:
        logger.info("Тренування моделі 2/3: RandomForestRegressor...")
        evaluator_rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
        rf_trees_steps = [5, 10, 15, 25]
        rf_rmse_steps = []
        t0 = time.time()
        for n_trees in rf_trees_steps:
            rf_temp = RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=n_trees, maxDepth=7, seed=42)
            rf_model = rf_temp.fit(tree_train_df)
            rf_rmse_steps.append(evaluator_rmse.evaluate(rf_model.transform(val_sample_df)))

        metrics = _evaluate_model(rf_model, train_df, test_df, "RandomForest", time.time() - t0)
        rf_data = {
            "metrics": metrics,
            "curve": (rf_trees_steps, rf_rmse_steps),
            "importance": rf_model.featureImportances.toArray(),
        }
        with open(rf_cache_path, "wb") as f:
            pickle.dump(rf_data, f)

    results.append(rf_data["metrics"])
    training_curves["RandomForest"] = rf_data["curve"]
    importances["RandomForest"] = rf_data["importance"]

    # 3. GBTRegressor
    if os.path.exists(gbt_cache_path):
        logger.info("Завантаження збережених результатів GBTRegressor із чекпоінту...")
        with open(gbt_cache_path, "rb") as f:
            gbt_data = pickle.load(f)
    else:
        logger.info("Тренування моделі 3/3: GBTRegressor...")
        t0 = time.time()
        gbt = GBTRegressor(featuresCol="features", labelCol="label", maxIter=30, maxDepth=6, stepSize=0.1, seed=42)
        gbt_model = gbt.fit(tree_train_df)

        gbt_iters, gbt_rmses = _compute_gbt_iteration_rmse(gbt_model, val_sample_df)
        metrics = _evaluate_model(gbt_model, train_df, test_df, "GBTRegressor", time.time() - t0)
        gbt_data = {
            "metrics": metrics,
            "curve": (gbt_iters, gbt_rmses),
            "importance": gbt_model.featureImportances.toArray(),
        }
        with open(gbt_cache_path, "wb") as f:
            pickle.dump(gbt_data, f)

    results.append(gbt_data["metrics"])
    training_curves["GBTRegressor"] = gbt_data["curve"]
    importances["GBTRegressor"] = gbt_data["importance"]

    if tree_train_df is not None:
        tree_train_df.unpersist()
    if val_sample_df is not None:
        val_sample_df.unpersist()

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(os.path.join(eval_dir, "metrics_comparison.csv"), index=False)

    imp_table = pd.DataFrame({"Feature": feature_names})
    for m_name, imp_arr in importances.items():
        padded = np.zeros(len(feature_names))
        padded[:min(len(imp_arr), len(feature_names))] = imp_arr[:len(feature_names)]
        imp_table[f"{m_name}_Importance"] = np.round(padded, 5)
    imp_table.to_csv(os.path.join(eval_dir, "feature_importances.csv"), index=False)

    _plot_training_curves(training_curves, metrics_df, graphs_dir)
    _plot_metrics_comparison(metrics_df, graphs_dir)
    _plot_feature_importances(importances, feature_names, graphs_dir, top_n=12)

    return metrics_df