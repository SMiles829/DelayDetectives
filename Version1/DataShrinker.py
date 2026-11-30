
from pathlib import Path
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parent.parent / "Data" / "2024"
RAW_FOLDER = DATA_ROOT / "raw"
OUTPUT = DATA_ROOT / "processed" / "flights_2024_sample.csv"
SAMPLE_SIZE = 100_000

columns = [
    "FL_DATE", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK",
    "OP_UNIQUE_CARRIER",
    "ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID",
    "CRS_DEP_TIME", "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME", "DISTANCE",
    "ARR_DEL15", "CANCELLED", "DIVERTED"
]

sampled_months = []

files = sorted(RAW_FOLDER.glob("*.csv"))

if not files:
    raise FileNotFoundError("No CSV files in data/raw")

for file in files:
    print(f"Processing: {file.name}")

    # DIVERTED is optional for older downloads
    df = pd.read_csv(
        file,
        usecols=lambda c: c in columns,
        low_memory=False
    )

    # Remove cancellations and diversions
    df = df[df["CANCELLED"] == 0]

    if "DIVERTED" in df.columns:
        df = df[df["DIVERTED"] == 0]

    # Only keep flights with a valid target
    df = df.dropna(subset=["ARR_DEL15"])

    # Only use 2024 data
    df["FL_DATE"] = pd.to_datetime(
        df["FL_DATE"], format="%m/%d/%Y %I:%M:%S %p"
    )
    df = df[df["FL_DATE"].dt.year == 2024]

    # Remove columns used only for filtering
    df = df.drop(
        columns=["CANCELLED", "DIVERTED"],
        errors="ignore"
    )

    # Randomly select up to 100,000 flights
    n = min(SAMPLE_SIZE, len(df))
    df = df.sample(n=n, random_state=42)

    sampled_months.append(df)

# Combine all monthly samples
combined = pd.concat(sampled_months, ignore_index=True)

# Sort chronologically to prepare for time-based splits
combined = combined.sort_values("FL_DATE")

# Count actual nonmissing numeric values
numeric_count = combined.select_dtypes(
    include="number"
).notna().sum().sum()

print("\nTotal flights:", len(combined))
print("Numeric values:", f"{numeric_count:,}")
print("Months:", sorted(combined["MONTH"].unique()))

if numeric_count <= 10_000_000:
    print("WARNING: Increase SAMPLE_SIZE to meet requirement.")
else:
    print("Dataset exceeds 10 million numeric values.")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
combined.to_csv(OUTPUT, index=False)

print("Saved:", OUTPUT)
