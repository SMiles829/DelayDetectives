"""Create the cleaned 2025 monthly sample used by restart_flight_delay.py."""
import argparse
from pathlib import Path
import pandas as pd
from flight_utils import load_month, month_path

ROOT = Path(__file__).resolve().parent

def prepare(data_dir, output, sample_per_month):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    parts = []
    for month in range(1, 13):
        rows, _ = load_month(month_path(data_dir, 2025, month), 2025, month)
        parts.append(rows.sample(n=min(sample_per_month, len(rows)), random_state=42+month))
    data = pd.concat(parts, ignore_index=True).sort_values(["month", "day_of_month"])
    count = int(data.select_dtypes(include="number").count().sum())
    if count <= 10_000_000:
        raise ValueError(f"Only {count:,} numeric values; increase sample size")
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)
    print(f"Saved {len(data):,} flights and {count:,} numeric values to {output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "Data/2025/raw")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "Data/2025/processed/flights_2025_sample.csv")
    parser.add_argument("--sample-per-month", type=int, default=100_000)
    args = parser.parse_args()
    if args.sample_per_month < 1:
        parser.error("--sample-per-month must be positive")
    prepare(args.data_dir, args.output, args.sample_per_month)
