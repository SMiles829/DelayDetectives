
from pathlib import Path
import pandas as pd

# Find the 2024 flight datasets
ROOT = Path(__file__).resolve().parent
RAW_FOLDER = ROOT.parent / "Data" / "2024" / "raw"

files = sorted(RAW_FOLDER.glob("flights_2024_*.csv"))

print("Number of files found:", len(files))

for file in files:
    print(file.name)

# Load January 2024 flight data
january = pd.read_csv(files[0])

# Display the dataset dimensions
print("\nDATASET SHAPE:")
print(january.shape)

# Display the first five flights
print("\nFIRST 5 FLIGHTS:")
print(january.head())

# Display all column names
print("\nCOLUMN NAMES:")
print(january.columns.tolist())


# Analyze January flight delays
print("\nFLIGHT DELAY ANALYSIS:")

# Count flights in each delay category
delay_counts = january["ARR_DEL15"].value_counts(dropna=False)

print(delay_counts)

# Calculate the percentage of delayed flights
valid_flights = january["ARR_DEL15"].dropna()

delay_percentage = (valid_flights == 1).mean() * 100

print(f"\nPercentage of delayed flights: {delay_percentage:.2f}%")

# Count cancelled flights
cancelled = (january["CANCELLED"] == 1).sum()

print(f"Cancelled flights: {cancelled}")

# Investigate missing arrival-delay labels
print("\nMISSING DATA ANALYSIS:")

missing_delays = january["ARR_DEL15"].isna().sum()
print("Missing arrival-delay labels:", missing_delays)

# Count diverted flights
diverted = (january["DIVERTED"] == 1).sum()
print("Diverted flights:", diverted)

# Check missing labels among cancelled flights
cancelled_missing = january.loc[
    january["CANCELLED"] == 1, "ARR_DEL15"
].isna().sum()

print("Cancelled flights with missing labels:", cancelled_missing)

# Check how many valid flights remain for modeling
clean_flights = january[
    (january["CANCELLED"] == 0) &
    (january["DIVERTED"] == 0) &
    (january["ARR_DEL15"].notna())
]

print("Flights remaining after cleaning:", len(clean_flights))

import matplotlib.pyplot as plt

# Count delayed and non-delayed flights after cleaning
delay_counts = clean_flights["ARR_DEL15"].value_counts()

# Prepare labels and counts
labels = ["Not Delayed", "Delayed"]
counts = [
    delay_counts.get(0, 0),
    delay_counts.get(1, 0)
]

# Create a bar chart
plt.figure(figsize=(8, 5))
plt.bar(labels, counts)

plt.title("Flight Delays - January 2024")
plt.xlabel("Flight Status")
plt.ylabel("Number of Flights")

# Save the graph
plt.savefig(ROOT / "january_flight_delays.png", bbox_inches="tight")

# Display the graph
plt.close()

# Analyze flight delays by airline
print("\nAIRLINE DELAY ANALYSIS:")

airline_delays = clean_flights.groupby(
    "OP_UNIQUE_CARRIER"
)["ARR_DEL15"].agg(["count", "mean"])

# Convert the average delay indicator into a percentage
airline_delays["delay_percentage"] = (
    airline_delays["mean"] * 100
)

# Sort airlines by highest delay percentage
airline_delays = airline_delays.sort_values(
    "delay_percentage", ascending=False
)

print(airline_delays[["count", "delay_percentage"]])

# Create a bar chart
plt.figure(figsize=(10, 6))

plt.bar(
    airline_delays.index,
    airline_delays["delay_percentage"]
)

plt.title("Flight Delay Percentage by Airline - January 2024")
plt.xlabel("Airline Code")
plt.ylabel("Delayed Flights (%)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(ROOT / "airline_delay_rates.png")
plt.close()

# Analyze flight delays across all 12 months
print("\nMONTHLY FLIGHT DELAY ANALYSIS:")

monthly_results = []

for file in files:
    df = pd.read_csv(
        file,
        usecols=["MONTH", "ARR_DEL15", "CANCELLED", "DIVERTED"]
    )

    # Keep completed flights with valid delay labels
    df = df[
        (df["CANCELLED"] == 0) &
        (df["DIVERTED"] == 0) &
        (df["ARR_DEL15"].notna())
    ]

    # Calculate monthly delay percentage
    delay_rate = df["ARR_DEL15"].mean() * 100

    monthly_results.append({
        "Month": int(df["MONTH"].iloc[0]),
        "Delay Percentage": delay_rate,
        "Total Flights": len(df)
    })

monthly_df = pd.DataFrame(monthly_results)
monthly_df = monthly_df.sort_values("Month")

print(monthly_df)

# Plot monthly delay percentages
plt.figure(figsize=(10, 5))

plt.plot(
    monthly_df["Month"],
    monthly_df["Delay Percentage"],
    marker="o"
)

plt.title("Monthly Flight Delay Rates - 2024")
plt.xlabel("Month")
plt.ylabel("Delayed Flights (%)")
plt.xticks(range(1, 13))
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(ROOT / "monthly_delay_rates.png")
plt.close()

# Analyze delays by scheduled departure hour
print("\nDEPARTURE TIME DELAY ANALYSIS:")

# Use January's cleaned flights
departure_df = clean_flights.copy()

# Convert scheduled departure time into an hour
departure_df["Departure_Hour"] = (
    departure_df["CRS_DEP_TIME"] // 100
)

# Calculate delay rate for each hour
hourly_delays = departure_df.groupby(
    "Departure_Hour"
)["ARR_DEL15"].mean() * 100

print(hourly_delays)

# Create a graph
plt.figure(figsize=(10, 5))

plt.plot(
    hourly_delays.index,
    hourly_delays.values,
    marker="o"
)

plt.title("Flight Delay Rate by Departure Hour - January 2024")
plt.xlabel("Scheduled Departure Hour")
plt.ylabel("Delayed Flights (%)")
plt.xticks(range(0, 24))
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(ROOT / "departure_hour_delays.png")
plt.close()

# Verify dataset size for the ML project
print("\nFULL-YEAR DATASET SIZE:")

total_flights = monthly_df["Total Flights"].sum()

print(f"Total cleaned flights: {total_flights:,}")

# Count numeric feature values in the cleaned dataset
numeric_columns = [
    "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK",
    "ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID",
    "CRS_DEP_TIME", "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME", "DISTANCE", "ARR_DEL15"
]

total_numeric_values = 0

for file in files:
    df = pd.read_csv(
        file,
        usecols=numeric_columns + ["CANCELLED", "DIVERTED"]
    )

    df = df[
        (df["CANCELLED"] == 0) &
        (df["DIVERTED"] == 0) &
        (df["ARR_DEL15"].notna())
    ]

    total_numeric_values += (
        df[numeric_columns].notna().sum().sum()
    )

print(f"Total numeric values: {total_numeric_values:,}")

if total_numeric_values > 10_000_000:
    print("Dataset meets the project requirement!")
else:
    print("Dataset does not meet the requirement.")
