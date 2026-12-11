
import pandas as pd
import numpy as np
import joblib
import time
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor
)

from sklearn.model_selection import (
    TimeSeriesSplit,
    RandomizedSearchCV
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
    DATA_DIR / "train.csv",
    parse_dates=["Date", "Next_Date"]
)

val_df = pd.read_csv(
    DATA_DIR / "validation.csv",
    parse_dates=["Date", "Next_Date"]
)

train_df = train_df.sort_values(
    ["Date", "City"]
).reset_index(drop=True)

print("=" * 65)
print("AQI HYPERPARAMETER TUNING")
print("=" * 65)

print("\nTraining Records:", len(train_df))
print("Validation Records:", len(val_df))

# ==========================================
# 3. FEATURES AND TARGET
# ==========================================

FEATURES = [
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

TARGET = "Next_Day_AQI"

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = val_df[FEATURES]
y_val = val_df[TARGET]

# ==========================================
# 4. DATE-BASED CROSS VALIDATION
# ==========================================

unique_dates = (
    train_df["Date"]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

tscv = TimeSeriesSplit(n_splits=4)

cv_splits = []

print("\nTIME-SERIES CROSS VALIDATION")

for fold, (train_idx, val_idx) in enumerate(
    tscv.split(unique_dates),
    start=1
):

    fold_train_dates = unique_dates.iloc[
        train_idx
    ]

    fold_val_dates = unique_dates.iloc[
        val_idx
    ]

    fold_val_start = fold_val_dates.min()

    train_mask = (
        train_df["Date"].isin(fold_train_dates)
        & (
            train_df["Next_Date"]
            < fold_val_start
        )
    )

    val_mask = train_df["Date"].isin(
        fold_val_dates
    )

    row_train_idx = np.flatnonzero(
        train_mask.to_numpy()
    )

    row_val_idx = np.flatnonzero(
        val_mask.to_numpy()
    )

    assert len(row_train_idx) > 0
    assert len(row_val_idx) > 0

    assert (
        train_df.iloc[row_train_idx]["Next_Date"].max()
        <
        train_df.iloc[row_val_idx]["Date"].min()
    )

    cv_splits.append(
        (row_train_idx, row_val_idx)
    )

    print("\nFold:", fold)

    print(
        "Training Records:",
        len(row_train_idx)
    )

    print(
        "Validation Records:",
        len(row_val_idx)
    )

    print(
        "Validation Start:",
        fold_val_start.date()
    )

    print("Date Leakage Check: PASSED")

# ==========================================
# 5. MODELS
# ==========================================

models = {

    "Extra Trees": ExtraTreesRegressor(
        random_state=42,
        n_jobs=1
    ),

    "Random Forest": RandomForestRegressor(
        random_state=42,
        n_jobs=1
    )
}

# ==========================================
# 6. HYPERPARAMETER SEARCH SPACE
# ==========================================

param_grid = {

    "model__n_estimators": [
        100, 150, 200, 300
    ],

    "model__max_depth": [
        8, 10, 12, 15, 20, None
    ],

    "model__min_samples_split": [
        2, 5, 10, 15
    ],

    "model__min_samples_leaf": [
        2, 3, 5, 8, 10
    ],

    "model__max_features": [
        0.5, 0.7, 0.9, 1.0
    ]
}

# ==========================================
# 7. EVALUATION FUNCTION
# ==========================================

def evaluate(y_true, y_pred):

    return {

        "MAE": mean_absolute_error(
            y_true, y_pred
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_true, y_pred
            )
        ),

        "R2": r2_score(
            y_true, y_pred
        )
    }

# ==========================================
# 8. LOAD EXISTING CANDIDATE
# ==========================================

candidate = joblib.load(
    MODEL_DIR / "advanced_aqi_candidate.pkl"
)

candidate_features = candidate["features"]

candidate_pred = candidate["pipeline"].predict(
    val_df[candidate_features]
)

candidate_metrics = evaluate(
    y_val,
    candidate_pred
)

baseline_metrics = evaluate(
    y_val,
    val_df["AQI"]
)

print("\nBASELINE MAE:",
      round(baseline_metrics["MAE"], 4))

print("EXISTING CANDIDATE MAE:",
      round(candidate_metrics["MAE"], 4))

# Keep existing candidate if tuning
# does not improve validation performance.

best_model = candidate["pipeline"]

best_name = candidate["model_name"]

best_features = candidate_features.copy()

best_mae = candidate_metrics["MAE"]

best_source = "Original Candidate"

results = []

# ==========================================
# 9. RANDOMIZED SEARCH CV
# ==========================================

for name, model in models.items():

    print("\n" + "=" * 65)
    print("TUNING:", name)
    print("=" * 65)

    start_time = time.time()

    pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),

        ("model", model)
    ])

    search = RandomizedSearchCV(

        estimator=pipeline,

        param_distributions=param_grid,

        n_iter=15,

        scoring="neg_mean_absolute_error",

        cv=cv_splits,

        n_jobs=2,

        random_state=42,

        verbose=2,

        refit=True,

        error_score="raise"
    )

    search.fit(
        X_train,
        y_train
    )

    tuned_model = search.best_estimator_

    train_pred = tuned_model.predict(
        X_train
    )

    val_pred = tuned_model.predict(
        X_val
    )

    train_metrics = evaluate(
        y_train,
        train_pred
    )

    val_metrics = evaluate(
        y_val,
        val_pred
    )

    cv_mae = -search.best_score_

    r2_gap = (
        train_metrics["R2"]
        - val_metrics["R2"]
    )

    elapsed = time.time() - start_time

    print("\nBEST PARAMETERS:")

    for key, value in search.best_params_.items():

        print(key, ":", value)

    print("\nCV MAE:", round(cv_mae, 4))

    print(
        "Training R2:",
        round(train_metrics["R2"], 4)
    )

    print(
        "Validation R2:",
        round(val_metrics["R2"], 4)
    )

    print(
        "Validation MAE:",
        round(val_metrics["MAE"], 4)
    )

    print(
        "Validation RMSE:",
        round(val_metrics["RMSE"], 4)
    )

    print("R2 Gap:", round(r2_gap, 4))

    print("Time:", round(elapsed, 2), "seconds")

    results.append({

        "Model": name,

        "CV_MAE": cv_mae,

        "Train_MAE": train_metrics["MAE"],

        "Train_R2": train_metrics["R2"],

        "Validation_MAE": val_metrics["MAE"],

        "Validation_RMSE": val_metrics["RMSE"],

        "Validation_R2": val_metrics["R2"],

        "R2_Gap": r2_gap,

        "Best_Parameters": str(
            search.best_params_
        ),

        "Time_Seconds": elapsed
    })

    # Save detailed CV results

    cv_results = pd.DataFrame(
        search.cv_results_
    )

    filename = name.lower().replace(" ", "_")

    cv_results.to_csv(
        REPORT_DIR / f"{filename}_cv_results.csv",
        index=False
    )

    # Select using external validation MAE

    if val_metrics["MAE"] < best_mae:

        best_mae = val_metrics["MAE"]

        best_model = tuned_model

        best_name = name

        best_features = FEATURES.copy()

        best_source = "Hyperparameter Tuned"

# ==========================================
# 10. SAVE TUNING RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Validation_MAE"
).reset_index(drop=True)

results_df.to_csv(
    REPORT_DIR / "hyperparameter_tuning_results.csv",
    index=False
)

print("\n" + "=" * 65)

print("HYPERPARAMETER TUNING COMPARISON")

print("=" * 65)

print(
    results_df[[
        "Model",
        "CV_MAE",
        "Train_R2",
        "Validation_R2",
        "Validation_MAE",
        "Validation_RMSE",
        "R2_Gap"
    ]].round(4).to_string(index=False)
)

# ==========================================
# 11. SAVE SELECTED MODEL
# ==========================================

selected_artifact = {

    "pipeline": best_model,

    "model_name": best_name,

    "features": best_features,

    "feature_set": "With_Xylene"
        if "Xylene" in best_features
        else "Without_Xylene",

    "target": TARGET,

    "validation_mae": best_mae,

    "selection_source": best_source
}

joblib.dump(
    selected_artifact,
    MODEL_DIR / "tuned_aqi_candidate.pkl"
)

# ==========================================
# 12. COMPARISON GRAPH
# ==========================================

labels = [
    "Persistence Baseline",
    "Original Candidate"
] + results_df["Model"].tolist()

values = [
    baseline_metrics["MAE"],
    candidate_metrics["MAE"]
] + results_df["Validation_MAE"].tolist()

plt.figure(figsize=(10, 6))

plt.bar(
    labels,
    values,
    color=[
        "gray",
        "steelblue",
        "seagreen",
        "orange"
    ]
)

for i, value in enumerate(values):

    plt.text(
        i,
        value + 0.15,
        f"{value:.2f}",
        ha="center"
    )

plt.ylabel("Validation MAE")

plt.title(
    "AQI Hyperparameter Tuning Comparison"
)

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "tuning_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 13. FINAL REPORT
# ==========================================

print("\nSELECTED MODEL:", best_name)

print("Selection Source:", best_source)

print("Validation MAE:", round(best_mae, 4))

print(
    "Improvement Over Original Candidate:",
    round(
        (
            candidate_metrics["MAE"] - best_mae
        ) / candidate_metrics["MAE"] * 100,
        2
    ),
    "%"
)

print(
    "Improvement Over Baseline:",
    round(
        (
            baseline_metrics["MAE"] - best_mae
        ) / baseline_metrics["MAE"] * 100,
        2
    ),
    "%"
)

print("\nModel Saved:")

print(
    MODEL_DIR / "tuned_aqi_candidate.pkl"
)

print("\n" + "=" * 65)

print("HYPERPARAMETER TUNING COMPLETED")

print("=" * 65)
