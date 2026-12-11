
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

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
REPORT_DIR = BASE_DIR / "reports" / "final"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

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

test_df = pd.read_csv(
    DATA_DIR / "test.csv",
    parse_dates=["Date", "Next_Date"]
)

print("=" * 65)
print("AQI FINAL MODEL EVALUATION")
print("=" * 65)

print("\nTesting Records:", len(test_df))

print("Testing Cities:", test_df["City"].nunique())

print("Start Date:", test_df["Date"].min())

print("End Date:", test_df["Date"].max())

# ==========================================
# 3. LOAD SELECTED MODEL
# ==========================================

artifact = joblib.load(
    MODEL_DIR / "tuned_aqi_candidate.pkl"
)

model = artifact["pipeline"]

features = artifact["features"]

model_name = artifact["model_name"]

target = artifact["target"]

print("\nSelected Model:", model_name)

print("Total Features:", len(features))

print("Features:", features)

# ==========================================
# 4. DATA LEAKAGE CHECK
# ==========================================

assert (
    train_df["Next_Date"].max()
    < test_df["Date"].min()
)

assert (
    val_df["Next_Date"].max()
    < test_df["Date"].min()
)

assert target not in features

assert "Next_Date" not in features

print("\nDate Leakage Check: PASSED")

# ==========================================
# 5. TEST PREDICTIONS
# ==========================================

X_test = test_df[features]

y_test = test_df[target]

predictions = model.predict(X_test)

baseline_predictions = test_df["AQI"]

# ==========================================
# 6. EVALUATION FUNCTION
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

        "R2": (
            r2_score(y_true, y_pred)
            if len(y_true) > 1
            and np.var(y_true) > 0
            else np.nan
        )
    }

# ==========================================
# 7. FINAL TEST METRICS
# ==========================================

model_metrics = evaluate(
    y_test,
    predictions
)

baseline_metrics = evaluate(
    y_test,
    baseline_predictions
)

comparison = pd.DataFrame([

    {
        "Model": "Persistence Baseline",
        **baseline_metrics
    },

    {
        "Model": model_name,
        **model_metrics
    }
])

print("\nFINAL TEST PERFORMANCE")

print(
    comparison.round(4).to_string(
        index=False
    )
)

improvement = (
    (
        baseline_metrics["MAE"]
        - model_metrics["MAE"]
    )
    / baseline_metrics["MAE"]
    * 100
)

print(
    "\nMAE Improvement Over Baseline:",
    round(improvement, 2),
    "%"
)

comparison.to_csv(
    REPORT_DIR / "final_test_metrics.csv",
    index=False
)

# ==========================================
# 8. PREDICTION REPORT
# ==========================================

results = test_df[
    ["City", "Date", "Next_Date", "AQI"]
].copy()

results["Actual_AQI"] = y_test.to_numpy()

results["Predicted_AQI"] = predictions

results["Baseline_AQI"] = (
    baseline_predictions.to_numpy()
)

results["Error"] = (
    results["Actual_AQI"]
    - results["Predicted_AQI"]
)

results["Absolute_Error"] = (
    results["Error"].abs()
)

results["Baseline_Absolute_Error"] = (
    results["Actual_AQI"]
    - results["Baseline_AQI"]
).abs()

# Identify cities seen during training

seen_cities = set(train_df["City"])

results["City_Status"] = np.where(

    results["City"].isin(seen_cities),

    "Seen City",

    "Unseen City"
)

results.to_csv(
    REPORT_DIR / "final_predictions.csv",
    index=False
)

# ==========================================
# 9. CITY-WISE PERFORMANCE
# ==========================================

city_results = []

for city, group in results.groupby("City"):

    metrics = evaluate(
        group["Actual_AQI"],
        group["Predicted_AQI"]
    )

    city_results.append({

        "City": city,

        "Records": len(group),

        "City_Status":
            group["City_Status"].iloc[0],

        **metrics,

        "Baseline_MAE":
            group["Baseline_Absolute_Error"].mean()
    })

city_df = pd.DataFrame(city_results)

city_df = city_df.sort_values("MAE")

city_df.to_csv(
    REPORT_DIR / "city_wise_performance.csv",
    index=False
)

print("\nCITY-WISE PERFORMANCE")

print(
    city_df.round(4).to_string(
        index=False
    )
)

# ==========================================
# 10. SEEN VS UNSEEN CITIES
# ==========================================

group_results = []

for status, group in results.groupby(
    "City_Status"
):

    metrics = evaluate(
        group["Actual_AQI"],
        group["Predicted_AQI"]
    )

    group_results.append({

        "City_Status": status,

        "Records": len(group),

        "Cities": group["City"].nunique(),

        **metrics,

        "Baseline_MAE":
            group["Baseline_Absolute_Error"].mean()
    })

group_df = pd.DataFrame(group_results)

print("\nSEEN VS UNSEEN CITIES")

print(
    group_df.round(4).to_string(
        index=False
    )
)

group_df.to_csv(
    REPORT_DIR / "seen_vs_unseen_cities.csv",
    index=False
)

# ==========================================
# 11. EXTREME AQI ERROR ANALYSIS
# ==========================================

extreme_results = []

for label, group in [

    (
        "AQI 500 or below",
        results[results["Actual_AQI"] <= 500]
    ),

    (
        "AQI above 500",
        results[results["Actual_AQI"] > 500]
    )

]:

    if not group.empty:

        extreme_results.append({

            "AQI_Group": label,

            "Records": len(group),

            **evaluate(
                group["Actual_AQI"],
                group["Predicted_AQI"]
            ),

            "Baseline_MAE":
                group["Baseline_Absolute_Error"].mean()
        })

extreme_df = pd.DataFrame(extreme_results)

print("\nEXTREME AQI ANALYSIS")

print(
    extreme_df.round(4).to_string(
        index=False
    )
)

extreme_df.to_csv(
    REPORT_DIR / "extreme_aqi_analysis.csv",
    index=False
)

# ==========================================
# 12. GRAPH SETTINGS
# ==========================================

sns.set_theme(style="whitegrid")

# ==========================================
# 13. ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(9, 7))

plt.scatter(
    y_test,
    predictions,
    alpha=0.4,
    color="steelblue"
)

low = min(
    y_test.min(),
    predictions.min()
)

high = max(
    y_test.max(),
    predictions.max()
)

plt.plot(
    [low, high],
    [low, high],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual AQI")

plt.ylabel("Predicted AQI")

plt.title("Actual vs Predicted AQI")

plt.legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "actual_vs_predicted.png",
    dpi=200
)

plt.close()

# ==========================================
# 14. PREDICTION ERROR DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    results["Error"],
    bins=60,
    kde=True,
    color="steelblue"
)

plt.axvline(
    0,
    color="red",
    linestyle="--"
)

plt.xlabel("Actual AQI - Predicted AQI")

plt.title("Prediction Error Distribution")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "prediction_error.png",
    dpi=200
)

plt.close()

# ==========================================
# 15. CITY-WISE MAE GRAPH
# ==========================================

plt.figure(figsize=(11, 10))

plt.barh(
    city_df["City"],
    city_df["MAE"],
    color="steelblue"
)

plt.gca().invert_yaxis()

plt.xlabel("Mean Absolute Error")

plt.title("City-wise AQI Prediction Performance")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "city_wise_mae.png",
    dpi=200
)

plt.close()

# ==========================================
# 16. FEATURE IMPORTANCE
# ==========================================

regressor = model.named_steps["model"]

if hasattr(regressor, "feature_importances_"):

    importance_df = pd.DataFrame({

        "Feature": features,

        "Importance":
            regressor.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    print("\nFEATURE IMPORTANCE")

    print(
        importance_df.round(4).to_string(
            index=False
        )
    )

    importance_df.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        importance_df["Feature"],
        importance_df["Importance"],
        color="seagreen"
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Importance")

    plt.title("Extra Trees Feature Importance")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "feature_importance.png",
        dpi=200
    )

    plt.close()

# ==========================================
# 17. MONTHLY PERFORMANCE
# ==========================================

results["Month"] = (
    results["Next_Date"]
    .dt.to_period("M")
    .astype(str)
)

monthly = results.groupby("Month").agg(

    Records=("Actual_AQI", "size"),

    Actual_AQI=("Actual_AQI", "mean"),

    Predicted_AQI=("Predicted_AQI", "mean"),

    MAE=("Absolute_Error", "mean"),

    Baseline_MAE=(
        "Baseline_Absolute_Error",
        "mean"
    )

).reset_index()

monthly.to_csv(
    REPORT_DIR / "monthly_performance.csv",
    index=False
)

plt.figure(figsize=(12, 6))

plt.plot(
    monthly["Month"],
    monthly["Actual_AQI"],
    marker="o",
    label="Actual AQI"
)

plt.plot(
    monthly["Month"],
    monthly["Predicted_AQI"],
    marker="s",
    label="Predicted AQI"
)

plt.xticks(rotation=45)

plt.ylabel("Average AQI")

plt.title("Monthly Actual vs Predicted AQI")

plt.legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "monthly_aqi_comparison.png",
    dpi=200
)

plt.close()

# ==========================================
# 18. BASELINE COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    comparison["Model"],
    comparison["MAE"],
    color=["gray", "seagreen"]
)

for i, value in enumerate(comparison["MAE"]):

    plt.text(
        i,
        value,
        f"{value:.2f}",
        ha="center",
        va="bottom"
    )

plt.ylabel("Test MAE")

plt.title("Baseline vs Machine Learning")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "baseline_vs_ml.png",
    dpi=200
)

plt.close()

# ==========================================
# 19. FINAL STATUS
# ==========================================

print("\n" + "=" * 65)

print("FINAL MODEL PERFORMANCE")

print("=" * 65)

print("Model:", model_name)

print("Test R2:", round(model_metrics["R2"], 4))

print("Test MAE:", round(model_metrics["MAE"], 4))

print("Test RMSE:", round(model_metrics["RMSE"], 4))

print(
    "Baseline Improvement:",
    round(improvement, 2),
    "%"
)

print("\nAll Reports Saved In:")

print(REPORT_DIR)

print("\n" + "=" * 65)

print("FINAL MODEL EVALUATION COMPLETED")

print("=" * 65)
