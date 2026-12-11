
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "processed_aqi.csv"

OUTPUT_DIR = BASE_DIR / "dataset" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load processed dataset
df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date", "Next_Date"]
)

df = df.sort_values(
    ["Date", "City"]
).reset_index(drop=True)

print("=" * 60)
print("AQI CHRONOLOGICAL DATASET SPLITTING")
print("=" * 60)

print("\nTotal Records:", len(df))

# Get unique dates
unique_dates = (
    df["Date"]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

total_dates = len(unique_dates)

train_index = int(total_dates * 0.70)
val_index = int(total_dates * 0.85)

validation_start = unique_dates.iloc[train_index]
test_start = unique_dates.iloc[val_index]

print("\nTotal Unique Dates:", total_dates)
print("Validation Start:", validation_start)
print("Testing Start:", test_start)

# Training dataset
train_df = df[
    (df["Date"] < validation_start)
    & (df["Next_Date"] < validation_start)
].copy()

# Validation dataset
val_df = df[
    (df["Date"] >= validation_start)
    & (df["Date"] < test_start)
    & (df["Next_Date"] < test_start)
].copy()

# Testing dataset
test_df = df[
    df["Date"] >= test_start
].copy()

# Data leakage checking
assert not train_df.empty
assert not val_df.empty
assert not test_df.empty

assert (
    train_df["Next_Date"].max()
    < val_df["Date"].min()
), "Training-Validation leakage detected"

assert (
    val_df["Next_Date"].max()
    < test_df["Date"].min()
), "Validation-Testing leakage detected"

print("\nData Leakage Check: PASSED")

# Dataset report
datasets = {
    "Training": train_df,
    "Validation": val_df,
    "Testing": test_df
}

for name, data in datasets.items():

    print("\n" + "-" * 50)
    print(name.upper(), "DATASET")
    print("Records:", len(data))
    print("Start Date:", data["Date"].min())
    print("End Date:", data["Date"].max())
    print("Last Target Date:", data["Next_Date"].max())
    print("Cities:", data["City"].nunique())

    print(
        "Percentage:",
        round(len(data) / len(df) * 100, 2)
    )

# Save datasets
train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_df.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

used_records = (
    len(train_df)
    + len(val_df)
    + len(test_df)
)

print("\nTotal Used Records:", used_records)

print(
    "Boundary Records Excluded:",
    len(df) - used_records
)

print("\nDatasets Saved In:", OUTPUT_DIR)

print("\n" + "=" * 60)
print("DATASET SPLITTING COMPLETED")
print("=" * 60)
