
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "city_day.csv"

OUTPUT_PATH = (
    BASE_DIR / "dataset" / "processed_aqi.csv"
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("AQI ADVANCED DATA PREPROCESSING")
print("=" * 60)

print("\nOriginal Shape:", df.shape)

# ==========================================
# 3. CONVERT DATE COLUMN
# ==========================================

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df = df.dropna(subset=["City", "Date"])

# ==========================================
# 4. REMOVE DUPLICATES
# ==========================================

df = df.drop_duplicates(
    subset=["City", "Date"]
)

# ==========================================
# 5. SORT DATA
# ==========================================

df = df.sort_values(
    ["City", "Date"]
).reset_index(drop=True)

# ==========================================
# 6. SELECT NUMERICAL FEATURES
# ==========================================

features = [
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

for col in features:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    # Replace negative measurements
    # with missing values

    df.loc[df[col] < 0, col] = np.nan

# ==========================================
# 7. CREATE NEXT-DAY TARGET
# ==========================================

df["Next_Day_AQI"] = (
    df.groupby("City")["AQI"].shift(-1)
)

df["Next_Date"] = (
    df.groupby("City")["Date"].shift(-1)
)

# Check consecutive dates

df["Date_Gap"] = (
    df["Next_Date"] - df["Date"]
).dt.days

# Keep only genuine next-day records

df = df[df["Date_Gap"] == 1].copy()

# Remove missing current and target AQI

df = df.dropna(
    subset=["AQI", "Next_Day_AQI"]
)

# ==========================================
# 8. REMOVE UNUSED COLUMNS
# ==========================================

df = df.drop(
    columns=["AQI_Bucket", "Date_Gap"],
    errors="ignore"
)

# ==========================================
# 9. CHRONOLOGICAL SORTING
# ==========================================

df = df.sort_values(
    ["Date", "City"]
).reset_index(drop=True)

# ==========================================
# 10. DATA QUALITY REPORT
# ==========================================

print("\nProcessed Shape:", df.shape)

print("\nTotal Cities:", df["City"].nunique())

print("\nStart Date:", df["Date"].min())

print("End Date:", df["Date"].max())

print("\nMissing Values:")

print(df[features].isnull().sum())

print("\nTarget Statistics:")

print(df["Next_Day_AQI"].describe())

print("\nAQI Above 500:")

print((df["AQI"] > 500).sum())

# ==========================================
# 11. SAVE PROCESSED DATASET
# ==========================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nProcessed Dataset Saved:")

print(OUTPUT_PATH)

print("\n" + "=" * 60)

print("DATA PREPROCESSING COMPLETED")

print("=" * 60)
