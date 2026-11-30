"""Paired experiment: do past airline/airport/route outcomes improve prediction?"""

import argparse
import gc
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from historical_features import FEATURE_COLUMNS, HistoryFeatures
from train_model import (
    ROOT, ORIGINAL_PARAMS, TARGET, build_model, evaluate_validation,
    load_clean_data, predict_in_batches, prepare_features, sample_training_data,
    split_monthly_files, threshold_metrics,
)


def add_history(frame, history_features):
    """Keep positional alignment even when sampled rows have nonconsecutive indexes."""
    features = prepare_features(frame)
    if not features.index.equals(history_features.index):
        raise ValueError("Historical features and flights are not aligned")
    for column in FEATURE_COLUMNS:
        features[column] = history_features[column].to_numpy()
    return features


def available_training_rows(frame, lag_days):
    """Apply label availability to model fitting as well as historical features."""
    dates = pd.to_datetime({"year": 2024, "month": frame["MONTH"].to_numpy(),
                            "day": frame["DAY_OF_MONTH"].to_numpy()})
    cutoff = datetime(2024, 9, 1) - timedelta(days=lag_days)
    return frame.loc[(dates <= cutoff).to_numpy()].copy()


def run_experiment(args):
    splits = split_monthly_files(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print("Paired comparison: identical sample and fixed HGB settings; only features differ.", flush=True)
    print("Loading January-August and building strictly lagged training history...", flush=True)
    train = load_clean_data(splits["train"])
    before_embargo = len(train)
    train = available_training_rows(train, args.history_lag_days)
    print(f"Label-availability embargo excludes {before_embargo - len(train):,} rows at the validation boundary.", flush=True)
    history = HistoryFeatures(lag_days=args.history_lag_days, smoothing=args.smoothing)
    start = perf_counter()
    train_history = history.fit_transform(train)
    print(f"History built in {perf_counter() - start:.1f}s from {len(train):,} flights.", flush=True)
    sample = sample_training_data(train, args.train_samples, args.seed)
    X_history = add_history(sample, train_history.loc[sample.index])
    X_schedule = prepare_features(sample)
    y_train = sample[TARGET].astype(int)
    training_counts = {"before_embargo": before_embargo, "available": len(train),
                       "excluded_by_embargo": before_embargo - len(train), "sample": len(sample)}
    del train_history, train, sample
    gc.collect()

    print("Loading September-October; history stays frozen at the training cutoff...", flush=True)
    validation = load_clean_data(splits["validation"])
    X_val_history = add_history(validation, history.transform(validation))
    X_val_schedule = prepare_features(validation)
    y_val = validation[TARGET].astype(int)
    del validation

    fitted, validation_rows, sweeps = {}, [], []
    for name, train_features, val_features, extra_columns in [
        ("schedule_only", X_schedule, X_val_schedule, ()),
        ("with_history", X_history, X_val_history, FEATURE_COLUMNS),
    ]:
        model = build_model(ORIGINAL_PARAMS, random_state=args.seed,
                            extra_numerical_features=extra_columns)
        # Fixed 100 rounds for both. Random early-stopping folds are inappropriate
        # here: later rows' history can contain earlier held-out rows' outcomes.
        model.set_params(classifier__early_stopping=False)
        print(f"\nFitting {name} on {len(y_train):,} identical sampled flights...", flush=True)
        start = perf_counter()
        model.fit(train_features, y_train)
        fit_seconds = perf_counter() - start
        print(f"  Fit completed in {fit_seconds:.1f}s; evaluating validation data...", flush=True)
        metrics, sweep = evaluate_validation(model, val_features, y_val, args.batch_size)
        row = {"Model": name, "Training Samples": len(y_train),
               "Validation Samples": len(y_val), "Fit Seconds": fit_seconds,
               **ORIGINAL_PARAMS, **metrics}
        validation_rows.append(row)
        fitted[name] = model
        sweeps.extend({"Model": name, **point} for point in sweep)
        pd.DataFrame(validation_rows).to_csv(args.output_dir / "validation_results.csv", index=False)
        pd.DataFrame(sweeps).to_csv(args.output_dir / "validation_thresholds.csv", index=False)
        print(f"  AP={metrics['Average Precision']:.4f}; F1={metrics['F1']:.4f}; "
              f"precision={metrics['Precision']:.4f}; recall={metrics['Recall']:.4f}", flush=True)
        gc.collect()

    selected = max(validation_rows, key=lambda row: (row["Average Precision"], row["F1"]))
    selection = {
        "selected": selected,
        "validation_models": validation_rows,
        "selection_rule": "Validation average precision; validation F1 breaks ties. Reference is eligible.",
        "threshold_rule": "Maximum validation F1, highest threshold on exact ties",
        "training_counts": training_counts,
        "history_features": list(FEATURE_COLUMNS),
        "history_lag_days": args.history_lag_days,
        "training_label_cutoff": str((datetime(2024, 9, 1) - timedelta(days=args.history_lag_days)).date()),
        "history_smoothing": args.smoothing,
        "history_cold_start_prior": 0.2,
        "history_policy": "Training rows use earlier training dates only. Both model fitting and frozen history honor the label-availability embargo before September 1; no validation/test outcomes enter history.",
        "availability_assumption": "Labels available after the configured day lag; publication/actual arrival timestamps are absent from these inputs.",
        "early_stopping": False,
        "seed": args.seed, "sklearn_version": sklearn.__version__,
        "files": {name: [file.name for file in files] for name, files in splits.items()},
        "evaluation_note": "Existing Nov-Dec holdout has been inspected in earlier experiments; this is not a new untouched test set.",
    }
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"\nSelection frozen before testing: {selected['Model']}", flush=True)
    del X_history, X_schedule, X_val_history, X_val_schedule, y_train, y_val
    # Loop variables otherwise retain their last large frames.
    del train_features, val_features
    gc.collect()

    print("Loading November-December for the preplanned final comparison...", flush=True)
    test = load_clean_data(splits["test"])
    X_test_schedule = prepare_features(test)
    X_test_history = add_history(test, history.transform(test))
    y_test = test[TARGET].astype(int)
    del test
    final_rows = []
    for row in validation_rows:
        name = row["Model"]
        features = X_test_history if name == "with_history" else X_test_schedule
        probabilities = predict_in_batches(fitted[name], features, args.batch_size)
        ap = float(average_precision_score(y_test, probabilities))
        for policy, threshold in [("fixed_0.25", 0.25), ("validation_max_f1", row["Threshold"])]:
            final_rows.append({"Model": name, "Selected": name == selected["Model"],
                               "Training Samples": training_counts["sample"],
                               "Test Samples": len(y_test), "Threshold Policy": policy,
                               "Average Precision": ap, "Test Delay Rate": float(y_test.mean()),
                               **threshold_metrics(y_test, probabilities, threshold)})
    results = pd.DataFrame(final_rows)
    results.to_csv(args.output_dir / "final_test_results.csv", index=False)
    print(results[["Model", "Threshold Policy", "Average Precision", "Precision", "Recall", "F1", "Accuracy"]].to_string(index=False), flush=True)
    print(f"\nCompleted. Results: {args.output_dir}", flush=True)
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent.parent / "Data" / "2024" / "raw")
    parser.add_argument("--train-samples", type=int, default=100_000, help="Identical sample for both models; 0 uses all Jan-Aug rows")
    parser.add_argument("--history-lag-days", type=int, default=2)
    parser.add_argument("--smoothing", type=float, default=50.0)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / datetime.now(timezone.utc).strftime("history_%Y%m%dT%H%M%S_%fZ"))
    args = parser.parse_args()
    if args.train_samples < 0 or args.history_lag_days < 1 or args.smoothing <= 0 or args.batch_size <= 0 or args.threads <= 0:
        parser.error("Positive settings required; --train-samples 0 means all training rows")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    with threadpool_limits(limits=arguments.threads):
        run_experiment(arguments)
