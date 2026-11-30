"""Compare larger-sample models without using test months for model selection."""

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
TARGET = "ARR_DEL15"
CATEGORICAL_FEATURES = ["OP_UNIQUE_CARRIER", "ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID"]
RAW_FEATURES = [
    "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", *CATEGORICAL_FEATURES,
    "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME", "DISTANCE",
]
NUMERICAL_FEATURES = [
    "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "CRS_ELAPSED_TIME", "DISTANCE",
    "DEP_MINUTES", "ARR_MINUTES",
]
ORIGINAL_PARAMS = dict(
    max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
    min_samples_leaf=20, l2_regularization=0.0,
)
# A deliberately small, serial search. The first candidate isolates sample size.
SEARCH_CONFIGS = [
    ("larger_sample_original_settings", ORIGINAL_PARAMS),
    ("slower_learning", dict(max_iter=300, learning_rate=0.05,
                             max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0)),
    ("more_leaves", dict(max_iter=300, learning_rate=0.05,
                         max_leaf_nodes=63, min_samples_leaf=50, l2_regularization=1.0)),
    ("more_regularization", dict(max_iter=300, learning_rate=0.05,
                                max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=10.0)),
]


def split_monthly_files(data_folder):
    """Validate filenames without opening the held-out test data."""
    files = [Path(data_folder) / f"flights_2024_{month:02d}.csv" for month in range(1, 13)]
    missing = [file.name for file in files if not file.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing monthly datasets: {', '.join(missing)}")
    return {"train": files[:8], "validation": files[8:10], "test": files[10:]}


def load_clean_data(files):
    columns = RAW_FEATURES + [TARGET, "CANCELLED", "DIVERTED"]
    dtypes = {column: "float32" for column in columns if column != "OP_UNIQUE_CARRIER"}
    dtypes["OP_UNIQUE_CARRIER"] = "str"
    frames = []
    for file in files:
        frame = pd.read_csv(file, usecols=columns, dtype=dtypes)
        expected_month = int(file.stem.rsplit("_", 1)[1])
        if not frame["MONTH"].eq(expected_month).all():
            raise ValueError(f"Month values do not match {file.name}")
        frame = frame.loc[
            frame["CANCELLED"].eq(0) & frame["DIVERTED"].eq(0) & frame[TARGET].notna(),
            RAW_FEATURES + [TARGET],
        ].copy()
        if frame.empty or not frame[TARGET].isin([0, 1]).all():
            raise ValueError(f"Empty data or invalid delay labels in {file.name}")
        # Fail explicitly instead of silently changing which flights are evaluated.
        if frame[RAW_FEATURES].isna().any().any():
            raise ValueError(f"Missing model features in {file.name}; inspect the input data")
        frames.append(frame)
        print(f"  {file.name}: {len(frame):,} cleaned flights", flush=True)
    result = pd.concat(frames, ignore_index=True)
    if result[TARGET].nunique() != 2:
        raise ValueError("Each split must contain both delayed and non-delayed flights")
    return result


def sample_training_data(frame, sample_size, random_state=42):
    if sample_size < 0:
        raise ValueError("Training sample size must be nonnegative (0 means all)")
    if sample_size == 0 or sample_size >= len(frame):
        return frame.copy()
    return frame.sample(n=sample_size, random_state=random_state).copy()


def prepare_features(frame):
    features = frame[RAW_FEATURES].copy()
    for column, new_column in [("CRS_DEP_TIME", "DEP_MINUTES"), ("CRS_ARR_TIME", "ARR_MINUTES")]:
        values = features.pop(column)
        invalid = values.isna() | (values < 0) | (values > 2400) | (values % 100 >= 60) | (values % 1 != 0)
        if invalid.any():
            raise ValueError(f"Invalid scheduled HHMM values in {column}")
        features[new_column] = ((values // 100) * 60 + values % 100).astype("float32")
    return features


def build_model(params=None, *, logistic=False, random_state=42, extra_numerical_features=()):
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=True,
                                      dtype=np.float32 if logistic else np.float64), CATEGORICAL_FEATURES),
        ("numerical", StandardScaler() if logistic else "passthrough",
         NUMERICAL_FEATURES + list(extra_numerical_features)),
    ], sparse_threshold=1.0)
    if logistic:
        classifier = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=random_state)
    else:
        classifier = HistGradientBoostingClassifier(
            **params, random_state=random_state, categorical_features=None,
            # Same policy for reference and candidates. Internal holdout uses Jan-Aug only.
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
        )
    steps = [("preprocessing", preprocessor)]
    if not logistic:
        steps.append(("dense", FunctionTransformer(to_dense)))
    return Pipeline([*steps, ("classifier", classifier)])


def to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix


def fit_model(model, features, labels):
    """Split raw rows before encoding to avoid duplicate multi-GB dense arrays."""
    classifier = model.named_steps["classifier"]
    if not isinstance(classifier, HistGradientBoostingClassifier):
        return model.fit(features, labels)
    # Match HGB's internal stratified split, including its derived random seed.
    rng = np.random.RandomState(classifier.random_state)
    split_seed = rng.randint(np.iinfo(np.uint32).max, dtype="u8")
    fit_rows, stop_rows = train_test_split(
        np.arange(len(features)), test_size=classifier.validation_fraction,
        stratify=labels, random_state=split_seed,
    )
    preprocessor = model.named_steps["preprocessing"]
    preprocessor.fit(features)
    fit_features = to_dense(preprocessor.transform(features.iloc[fit_rows]))
    stop_features = to_dense(preprocessor.transform(features.iloc[stop_rows]))
    classifier.fit(fit_features, labels.iloc[fit_rows],
                   X_val=stop_features, y_val=labels.iloc[stop_rows])
    return model


def predict_in_batches(model, features, batch_size=5000):
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    probabilities = np.empty(len(features), dtype=np.float64)
    for start in range(0, len(features), batch_size):
        end = min(start + batch_size, len(features))
        probabilities[start:end] = model.predict_proba(features.iloc[start:end])[:, 1]
    return probabilities


def select_threshold(y_true, probabilities):
    """Maximize validation F1; prefer the higher threshold for exact ties."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def threshold_metrics(y_true, probabilities, threshold):
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "Threshold": float(threshold),
        "Precision": float(precision_score(y_true, predictions, zero_division=0)),
        "Recall": float(recall_score(y_true, predictions, zero_division=0)),
        "F1": float(f1_score(y_true, predictions, zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, predictions)),
        "True Negatives": int(tn), "False Positives": int(fp),
        "False Negatives": int(fn), "True Positives": int(tp),
    }


def evaluate_validation(model, features, labels, batch_size):
    probabilities = predict_in_batches(model, features, batch_size)
    threshold = select_threshold(labels, probabilities)
    metrics = threshold_metrics(labels, probabilities, threshold)
    metrics["Average Precision"] = float(average_precision_score(labels, probabilities))
    metrics["F1 at 0.25"] = float(f1_score(labels, probabilities >= 0.25, zero_division=0))
    # A compact threshold sweep makes precision/recall tradeoffs reviewable.
    sweep = [threshold_metrics(labels, probabilities, value)
             for value in sorted(set(np.linspace(0.05, 0.95, 19).round(2)) | {threshold})]
    return metrics, sweep


def run_experiment(args):
    splits = split_monthly_files(args.data_dir)
    # A fresh directory prevents mixing partial runs with previously completed results.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print("Training: Jan-Aug | Validation: Sep-Oct | Final test: Nov-Dec", flush=True)
    print("Loading training data:", flush=True)
    train = load_clean_data(splits["train"])
    available_training = len(train)
    reference = sample_training_data(train, args.reference_samples, args.seed)
    sample = sample_training_data(train, args.train_samples, args.seed)
    split_counts = {"train_available": available_training, "train_sample": len(sample),
                    "reference_sample": len(reference)}
    sample_months = {str(int(month)): int(count) for month, count in sample["MONTH"].value_counts().sort_index().items()}
    del train
    X_reference, y_reference = prepare_features(reference), reference[TARGET].astype(int)
    X_train, y_train = prepare_features(sample), sample[TARGET].astype(int)
    del reference, sample
    print(f"Training pool: {available_training:,}; experiment: {len(X_train):,}; reference: {len(X_reference):,}", flush=True)
    print("Loading validation data:", flush=True)
    validation = load_clean_data(splits["validation"])
    X_val, y_val = prepare_features(validation), validation[TARGET].astype(int)
    split_counts["validation"] = len(validation)
    del validation

    rows, threshold_rows = [], []

    def fit_and_score(name, model, features, labels, params):
        print(f"\nTraining {name} on {len(features):,} flights...", flush=True)
        start = perf_counter()
        fit_model(model, features, labels)
        fit_seconds = perf_counter() - start
        print(f"  Fit finished in {fit_seconds:.1f}s; evaluating validation flights...", flush=True)
        metrics, sweep = evaluate_validation(model, X_val, y_val, args.batch_size)
        iterations = np.asarray(model.named_steps["classifier"].n_iter_).max()
        row = {"Model": name, "Training Samples": len(features), "Validation Samples": len(y_val),
               **params, "Iterations Run": int(iterations), "Fit Seconds": fit_seconds, **metrics}
        rows.append(row)
        threshold_rows.extend({"Model": name, **point} for point in sweep)
        pd.DataFrame(rows).to_csv(args.output_dir / "validation_results.csv", index=False)
        pd.DataFrame(threshold_rows).to_csv(args.output_dir / "validation_thresholds.csv", index=False)
        print(f"  AP={metrics['Average Precision']:.4f}, F1={metrics['F1']:.4f}, "
              f"precision={metrics['Precision']:.4f}, recall={metrics['Recall']:.4f}, "
              f"threshold={metrics['Threshold']:.4f}, iterations={iterations}", flush=True)
        return row

    logistic = build_model(logistic=True, random_state=args.seed)
    logistic_row = fit_and_score("logistic_regression", logistic, X_train, y_train, {})
    pd.DataFrame([logistic_row]).to_csv(args.output_dir / "baseline_results.csv", index=False)
    del logistic
    gc.collect()

    reference_model = build_model(ORIGINAL_PARAMS, random_state=args.seed)
    reference_row = fit_and_score("reference_original_settings", reference_model,
                                  X_reference, y_reference, ORIGINAL_PARAMS)
    del X_reference, y_reference
    best_model, best_row, best_key = None, None, (-np.inf, -np.inf)
    for name, params in SEARCH_CONFIGS:
        model = build_model(params, random_state=args.seed)
        row = fit_and_score(name, model, X_train, y_train, params)
        key = (row["Average Precision"], row["F1"])
        if key > best_key:
            best_model, best_row, best_key = model, row, key
        del model
        gc.collect()

    # Freeze every decision before reading any November/December flight records.
    selection = {
        "selection_rule": "Highest September-October average precision; F1 breaks ties",
        "threshold_rule": "Maximum September-October F1; highest threshold breaks ties",
        "selected": best_row, "reference": reference_row,
        "split_counts": split_counts, "sample_counts_by_month": sample_months,
        "files": {name: [file.name for file in files] for name, files in splits.items()},
        "seed": args.seed, "threads": args.threads, "sklearn_version": sklearn.__version__,
        "early_stopping": "10% internal Jan-Aug holdout, log-loss, patience 10",
        "validation_delay_rate": float(y_val.mean()),
        "validation_ap_change_vs_reference": best_row["Average Precision"] - reference_row["Average Precision"],
    }
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"\nLocked selection: {best_row['Model']}; threshold={best_row['Threshold']:.4f}", flush=True)
    del X_train, y_train, X_val, y_val
    gc.collect()
    print("Loading final test data (no further tuning):", flush=True)
    test = load_clean_data(splits["test"])
    X_test, y_test = prepare_features(test), test[TARGET].astype(int)
    del test
    final_rows = []
    for model, row in [(reference_model, reference_row), (best_model, best_row)]:
        probabilities = predict_in_batches(model, X_test, args.batch_size)
        ap = float(average_precision_score(y_test, probabilities))
        # Same fixed threshold isolates model changes; tuned thresholds show operating performance.
        for policy, threshold in [("fixed_0.25", 0.25), ("validation_max_f1", row["Threshold"])]:
            final_rows.append({
                "Model": row["Model"], "Training Samples": row["Training Samples"],
                "Test Samples": len(y_test), "Threshold Policy": policy,
                "Average Precision": ap, "Test Delay Rate": float(y_test.mean()),
                **threshold_metrics(y_test, probabilities, threshold),
            })
    results = pd.DataFrame(final_rows)
    results.to_csv(args.output_dir / "final_test_results.csv", index=False)
    print("\nFINAL TEST COMPARISON:", flush=True)
    print(results[["Model", "Threshold Policy", "Average Precision", "Precision", "Recall", "F1", "Accuracy"]].to_string(index=False), flush=True)
    print(f"\nResults saved to {args.output_dir}", flush=True)
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent.parent / "Data" / "2024" / "raw")
    parser.add_argument("--train-samples", type=int, default=500_000, help="Jan-Aug sample size; 0 uses all cleaned training flights")
    parser.add_argument("--reference-samples", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=5_000)
    parser.add_argument("--threads", type=int, default=4, help="Limit CPU use and parallel memory pressure")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / datetime.now(timezone.utc).strftime("experiment_%Y%m%dT%H%M%S_%fZ"))
    args = parser.parse_args()
    if args.train_samples < 0 or args.reference_samples <= 0 or args.batch_size <= 0 or args.threads <= 0:
        parser.error("Sample sizes, batch size and threads must be positive; --train-samples 0 means all")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    with threadpool_limits(limits=arguments.threads):
        run_experiment(arguments)
