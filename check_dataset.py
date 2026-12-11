
import pandas as pd
from pathlib import Path

# Dataset path
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "city_day.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("AIR QUALITY INDEX - DATASET QUALITY REPORT")
print("=" * 60)

# 1. Dataset shape
print("\n1. DATASET SHAPE")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# 2. Column names
print("\n2. COLUMN NAMES")
print(df.columns.tolist())

# 3. Data types
print("\n3. DATA TYPES")
print(df.dtypes)

# 4. Missing values
print("\n4. MISSING VALUES")

missing = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

print(missing)

# 5. Duplicate records
print("\n5. DUPLICATE RECORDS")
print("Total Duplicates:", df.duplicated().sum())
print(
    "Duplicate City-Date:",
    df.duplicated(subset=["City", "Date"]).sum()
)

# 6. Date range
print("\n6. DATE RANGE")

df["Date"] = pd.to_datetime(
    df["Date"], errors="coerce"
)

print("Invalid Dates:", df["Date"].isna().sum())
print("Start Date:", df["Date"].min())
print("End Date:", df["Date"].max())

# 7. City information
print("\n7. CITY INFORMATION")
print("Total Cities:", df["City"].nunique())
print(df["City"].value_counts())

# 8. AQI statistics
print("\n8. AQI STATISTICS")
print(df["AQI"].describe())

# 9. Unusual AQI values
print("\n9. UNUSUAL AQI VALUES")
print("AQI Below 0:", (df["AQI"] < 0).sum())
print("AQI Above 500:", (df["AQI"] > 500).sum())

print("\nTop 10 Highest AQI Records:")

print(
    df[["City", "Date", "AQI"]]
    .sort_values("AQI", ascending=False)
    .head(10)
)

# 10. Pollutant statistics
print("\n10. POLLUTANT STATISTICS")
print(df.describe().T)

print("\n" + "=" * 60)
print("DATASET QUALITY CHECK COMPLETED")
print("=" * 60)
