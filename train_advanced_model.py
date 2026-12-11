
import pandas as pd
import numpy as np
import joblib
import time
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset" / "splits"

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)

REPORT_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

train_df = pd.read_csv(
    DATA_DIR / "train.csv"
)

val_df = pd.read_csv(
    DATA_DIR / "validation.csv"
)

print("=" * 65)
print("AQI ADVANCED MACHINE LEARNING TRAINING")
print("=" * 65)

print("\nTraining Records:", len(train_df))
print("Validation Records:", len(val_df))

# ==========================================
# 3. FEATURE SELECTION
# ==========================================

ALL_FEATURES = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
    "AQI"
]

FEATURE_SETS = {

    "With_Xylene": ALL_FEATURES,

    "Without_Xylene": [
        feature
        for feature in ALL_FEATURES
        if feature != "Xylene"
    ]
}

TARGET = "Next_Day_AQI"

# ==========================================
# 4. MACHINE LEARNING MODELS
# ==========================================

def get_models():

    return {

        "Linear Regression":
            LinearRegression(),

        "Ridge Regression":
            Ridge(alpha=1.0),

        "Decision Tree":
            DecisionTreeRegressor(
                max_depth=12,
                min_samples_leaf=5,
                random_state=42
            ),

        "Random Forest":
            RandomForestRegressor(
                n_estimators=150,
                max_depth=15,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            ),

        "Extra Trees":
            ExtraTreesRegressor(
                n_estimators=150,
                max_depth=15,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            ),

        "Gradient Boosting":
            GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=4,
                random_state=42
            )
    }

# ==========================================
# 5. EVALUATION FUNCTION
# ==========================================

def evaluate_model(y_true, y_pred):

    mae = mean_absolute_error(
        y_true, y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true, y_pred
        )
    )

    r2 = r2_score(
        y_true, y_pred
    )

    return mae, rmse, r2

# ==========================================
# 6. BASELINE MODEL
# ==========================================

baseline_predictions = val_df["AQI"]

baseline_mae, baseline_rmse, baseline_r2 = (
    evaluate_model(
        val_df[TARGET],
        baseline_predictions
    )
)

print("\nBASELINE PERFORMANCE")

print("MAE:", round(baseline_mae, 4))

print("RMSE:", round(baseline_rmse, 4))

print("R2:", round(baseline_r2, 4))

# ==========================================
# 7. MODEL TRAINING
# ==========================================

results = []

best_mae = float("inf")

best_model = None

best_model_name = None

best_features = None

best_feature_set = None

for feature_set_name, features in FEATURE_SETS.items():

    print("\n" + "=" * 65)

    print("FEATURE SET:", feature_set_name)

    print("Total Features:", len(features))

    print("=" * 65)

    X_train = train_df[features]

    y_train = train_df[TARGET]

    X_val = val_df[features]

    y_val = val_df[TARGET]

    for model_name, model in get_models().items():

        print("\nTraining:", model_name)

        start_time = time.time()

        steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True
                )
            )
        ]

        # Scaling for linear models

        if model_name in [
            "Linear Regression",
            "Ridge Regression"
        ]:

            steps.append(
                ("scaler", StandardScaler())
            )

        steps.append(
            ("model", model)
        )

        pipeline = Pipeline(steps)

        # Fit only on training data

        pipeline.fit(
            X_train,
            y_train
        )

        # Predictions

        train_pred = pipeline.predict(
            X_train
        )

        val_pred = pipeline.predict(
            X_val
        )

        # Training metrics

        train_mae, train_rmse, train_r2 = (
            evaluate_model(
                y_train,
                train_pred
            )
        )

        # Validation metrics

        val_mae, val_rmse, val_r2 = (
            evaluate_model(
                y_val,
                val_pred
            )
        )

        training_time = (
            time.time() - start_time
        )

        r2_gap = train_r2 - val_r2

        results.append({

            "Model": model_name,

            "Feature_Set": feature_set_name,

            "Features": len(features),

            "Train_MAE": train_mae,

            "Train_RMSE": train_rmse,

            "Train_R2": train_r2,

            "Validation_MAE": val_mae,

            "Validation_RMSE": val_rmse,

            "Validation_R2": val_r2,

            "R2_Gap": r2_gap,

            "Time_Seconds": training_time
        })

        print(
            "Training R2:",
            round(train_r2, 4)
        )

        print(
            "Validation R2:",
            round(val_r2, 4)
        )

        print(
            "Validation MAE:",
            round(val_mae, 4)
        )

        print(
            "Validation RMSE:",
            round(val_rmse, 4)
        )

        print(
            "R2 Gap:",
            round(r2_gap, 4)
        )

        print(
            "Time:",
            round(training_time, 2),
            "seconds"
        )

        # Select model using validation MAE

        if val_mae < best_mae:

            best_mae = val_mae

            best_model = pipeline

            best_model_name = model_name

            best_features = features.copy()

            best_feature_set = feature_set_name

# ==========================================
# 8. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Validation_MAE"
).reset_index(drop=True)

print("\n" + "=" * 65)

print("FINAL VALIDATION MODEL COMPARISON")

print("=" * 65)

print(
    results_df[
        [
            "Model",
            "Feature_Set",
            "Train_R2",
            "Validation_R2",
            "Validation_MAE",
            "Validation_RMSE",
            "R2_Gap"
        ]
    ].round(4).to_string(index=False)
)

# Save comparison report

results_df.to_csv(
    REPORT_DIR / "advanced_model_results.csv",
    index=False
)

# ==========================================
# 9. BEST MODEL INFORMATION
# ==========================================

print("\nBEST CANDIDATE MODEL")

print("Model:", best_model_name)

print("Feature Set:", best_feature_set)

print("Total Features:", len(best_features))

print("Validation MAE:", round(best_mae, 4))

if baseline_mae > 0:

    improvement = (
        (baseline_mae - best_mae)
        / baseline_mae
    ) * 100

    print(
        "MAE Improvement Over Baseline:",
        round(improvement, 2),
        "%"
    )

# ==========================================
# 10. SAVE CANDIDATE MODEL
# ==========================================

model_artifact = {

    "pipeline": best_model,

    "model_name": best_model_name,

    "features": best_features,

    "feature_set": best_feature_set,

    "target": TARGET,

    "validation_mae": best_mae
}

joblib.dump(
    model_artifact,
    MODEL_DIR / "advanced_aqi_candidate.pkl"
)

# ==========================================
# 11. MODEL COMPARISON GRAPH
# ==========================================

labels = (
    results_df["Model"]
    + " - "
    + results_df["Feature_Set"]
)

plt.figure(figsize=(12, 8))

plt.barh(
    labels,
    results_df["Validation_MAE"],
    color="steelblue"
)

plt.axvline(
    baseline_mae,
    color="red",
    linestyle="--",
    label="Persistence Baseline"
)

plt.gca().invert_yaxis()

plt.xlabel("Validation MAE")

plt.title(
    "Advanced AQI Model Comparison"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "advanced_model_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 12. TRAIN VS VALIDATION GRAPH
# ==========================================

x = np.arange(len(results_df))

width = 0.35

plt.figure(figsize=(15, 7))

plt.bar(
    x - width / 2,
    results_df["Train_R2"],
    width,
    label="Training R2"
)

plt.bar(
    x + width / 2,
    results_df["Validation_R2"],
    width,
    label="Validation R2"
)

plt.xticks(
    x,
    labels,
    rotation=65,
    ha="right"
)

plt.ylabel("R2 Score")

plt.title(
    "Training vs Validation Performance"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "overfitting_analysis.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 13. FINAL STATUS
# ==========================================

print("\nCandidate Model Saved:")

print(
    MODEL_DIR / "advanced_aqi_candidate.pkl"
)

print("\nReports Saved In:")

print(REPORT_DIR)

print("\n" + "=" * 65)

print("ADVANCED MODEL TRAINING COMPLETED")

print("=" * 65)
