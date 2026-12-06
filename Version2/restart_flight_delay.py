"""Train/validate/test exclusively on the processed 2025 sample by calendar month."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from plot_results import create_graphs
from flight_utils import (SCHEDULE, DEPARTURE, TARGET, MODEL_SETTINGS,
                            build_model, predict, select_threshold, evaluation_rows)

ROOT = Path(__file__).resolve().parent
MODEL_FEATURES = {
    "schedule_only": SCHEDULE,
    "gate_departure_model": SCHEDULE + DEPARTURE,
    "gate_logistic_regression": SCHEDULE + DEPARTURE,
}
SPLIT_MONTHS = {"training": tuple(range(1, 9)), "validation": (9, 10), "test": (11, 12)}


def load_processed(path):
    data = pd.read_csv(path)
    columns = SCHEDULE + DEPARTURE + [TARGET]
    missing = set(columns) - set(data)
    if missing:
        raise ValueError(f"Missing processed columns: {sorted(missing)}")
    if data[columns].isna().any().any():
        raise ValueError("Processed model columns must not contain missing values")
    numeric = [c for c in columns if c != "carrier"]
    if not np.isfinite(data[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Processed numeric model values must be finite")
    if not data[TARGET].isin([0, 1]).all() or not data.departure_late.isin([0, 1]).all():
        raise ValueError("Expected binary arrival and departure indicators")
    if not data.departure_late.eq(data.departure_delay.ge(15)).all():
        raise ValueError("Departure indicator and delay minutes disagree")
    if set(data.month.unique()) != set(range(1, 13)):
        raise ValueError("Expected all twelve months, encoded as 1-12")
    dates = pd.to_datetime(dict(year=2025, month=data.month, day=data.day_of_month), errors="coerce")
    if dates.isna().any() or not dates.dt.dayofweek.add(1).eq(data.day_of_week).all():
        raise ValueError("Processed calendar fields do not agree with 2025 dates")
    for col in ("scheduled_departure", "scheduled_arrival"):
        if not (data[col].between(0, 1439) & data[col].mod(1).eq(0)).all():
            raise ValueError(f"{col} must be minutes after midnight")
    for flag in ("CANCELLED", "DIVERTED"):
        if flag in data and not data[flag].eq(0).all():
            raise ValueError(f"Processed data includes {flag} flights")
    return data


def split_processed(data):
    splits = {name: data.loc[data.month.isin(months)].copy()
              for name, months in SPLIT_MONTHS.items()}
    if any(frame[TARGET].nunique() != 2 for frame in splits.values()):
        raise ValueError("Each split must contain both arrival classes")
    return splits


def score_split(rows, models):
    labels = rows[TARGET].to_numpy()
    scores = {"always_on_time": np.zeros(len(rows)),
              "departure_15_minute_rule": rows.departure_late.to_numpy()}
    for name, model in models.items():
        scores[name] = predict(model, rows, MODEL_FEATURES[name])
    return labels, scores


def run(data_path, output, threads=4):
    data = load_processed(data_path)
    numeric_count = int(data.select_dtypes(include="number").count().sum())
    if numeric_count <= 10_000_000:
        raise ValueError(f"Dataset has {numeric_count:,} numeric values; requires >10 million")
    splits = split_processed(data)
    output.mkdir(parents=True, exist_ok=False)
    audit = data.groupby("month").agg(flights=(TARGET, "size"), delayed=(TARGET, "sum")).reset_index()
    audit["split"] = audit.month.map({m: name for name, months in SPLIT_MONTHS.items() for m in months})
    audit.to_csv(output / "data_audit.csv", index=False)
    print(f"Processed dataset: {len(data):,} flights, {numeric_count:,} numeric values", flush=True)
    for name, rows in splits.items():
        print(f"{name}: {len(rows):,} flights", flush=True)
    models = {}
    with threadpool_limits(limits=threads):
        for name, columns in MODEL_FEATURES.items():
            print(f"Fitting {name} on all January-August rows", flush=True)
            models[name] = build_model(logistic="logistic" in name).fit(
                splits["training"][columns], splits["training"][TARGET])
        labels, scores = score_split(splits["validation"], models)
        thresholds = dict(always_on_time=1.0, departure_15_minute_rule=.5)
        thresholds.update({name: select_threshold(labels, scores[name]) for name in models})
        validation = evaluation_rows(labels, scores, thresholds)
        selected = {stage: max((r for r in validation if r["prediction_time"] == stage),
                              key=lambda r: (r["average_precision"], r["f1"]))["model"]
                    for stage in ("before_departure", "gate_departure")}
        pd.DataFrame(validation).to_csv(output / "validation_metrics.csv", index=False)
        selection = dict(
            data_file=str(data_path.resolve()),
            data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
            source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            shared_code_sha256=hashlib.sha256((ROOT / "flight_utils.py").read_bytes()).hexdigest(),
            plot_code_sha256=hashlib.sha256((ROOT / "plot_results.py").read_bytes()).hexdigest(),
            dataset_rows=len(data), nonmissing_numeric_values=numeric_count,
            split_months=SPLIT_MONTHS, split_rows={k: len(v) for k, v in splits.items()},
            feature_names=MODEL_FEATURES, thresholds=thresholds,
            selected_model_per_stage=selected, model_settings=MODEL_SETTINGS,
            sklearn_version=sklearn.__version__,
            history_features="None; processed 2025 data only",
            threshold_rule="Maximum validation F1; ties use higher threshold",
            selection_rule="Validation average precision; F1 breaks ties",
            eligibility="Inherited from DataShrinker: cancelled/diverted excluded; processed CSV omits flags",
            evaluation_note="Retrospective calendar-month split; full August and October included. Previously examined test months, not an untouched holdout. Monthly exports do not establish real-time label availability.")
        (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        print("Selection saved. Scoring November-December without further tuning.", flush=True)
        labels, scores = score_split(splits["test"], models)
        test = pd.DataFrame(evaluation_rows(labels, scores, thresholds))
    test.to_csv(output / "test_metrics.csv", index=False)
    create_graphs(output)
    print(test[["model", "accuracy", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Results: {output}", flush=True)
    return test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "Data/2025/processed/flights_2025_sample.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / datetime.now(timezone.utc).strftime("2025_processed_%Y%m%dT%H%M%S_%fZ"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.data, args.output, args.threads)
