
import csv
from pathlib import Path

# Find the January flight dataset
file_path = Path.home() / "Downloads" / "FlightData_Jan25.csv"

# Read the column names and first five flights
with open(file_path, "r", newline="") as file:
    reader = csv.DictReader(file)

    print("DATASET COLUMNS:")
    print(reader.fieldnames)

    print("\nFIRST 5 FLIGHTS:")
    for i, row in enumerate(reader):
        if i == 5:
            break
        print(row)

# Count records and numerical values across all 12 months
total_rows = 0
total_numeric_values = 0

for file_path in sorted((Path.home() / "Downloads").glob("FlightData_*25.csv")):
    rows = 0
    numeric_values = 0

    with open(file_path, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            rows += 1

            for value in row.values():
                if value and value.strip():
                    try:
                        float(value)
                        numeric_values += 1
                    except ValueError:
                        pass

    total_rows += rows
    total_numeric_values += numeric_values

    print(f"{file_path.name}: {rows:,} flights")

print("\nTOTAL FLIGHTS:", f"{total_rows:,}")
print("TOTAL NUMERIC VALUES:", f"{total_numeric_values:,}")
print("MEETS 10 MILLION REQUIREMENT:",
      total_numeric_values > 10_000_000)
