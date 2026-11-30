"""Shared data preparation, classifiers, and metrics for the 2025 workflow."""

import calendar

from pathlib import Path

import numpy as np

import pandas as pd

import sklearn

from sklearn.compose import ColumnTransformer

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import average_precision_score, precision_recall_curve

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler

from threadpoolctl import threadpool_limits

TARGET = "ARR_DEL15"

SEED = 42

CATEGORIES = ["carrier", "origin", "destination"]

SCHEDULE = CATEGORIES + [
    "month", "day_of_month", "day_of_week", "scheduled_departure", "scheduled_arrival",
    "scheduled_duration", "distance",
]

DEPARTURE = ["departure_late", "departure_delay"]

SCHEDULE_FIELDS = {
    "OP_UNIQUE_CARRIER": "carrier",
    "ORIGIN_AIRPORT_ID": "origin",
    "DEST_AIRPORT_ID": "destination",
    "MONTH": "month",
    "DAY_OF_MONTH": "day_of_month",
    "DAY_OF_WEEK": "day_of_week",
    "CRS_DEP_TIME": "scheduled_departure",
    "CRS_ARR_TIME": "scheduled_arrival",
    "CRS_ELAPSED_TIME": "scheduled_duration",
    "DISTANCE": "distance",
}

MODEL_SETTINGS = dict(
    max_iter=180, max_leaf_nodes=31, min_samples_leaf=100, learning_rate=0.08,
    l2_regularization=5.0, early_stopping=False, random_state=SEED,
)

def clock_minutes(hhmm):
    valid = hhmm.between(0, 2400) & (hhmm % 100 < 60) & (hhmm % 1 == 0)
    return ((hhmm // 100 * 60 + hhmm % 100) % 1440).where(valid)

def month_path(directory, year, month):
    filenames = [f"flights_{year}_{month:02d}.csv", f"FlightData_{calendar.month_abbr[month]}{year % 100}.csv"]
    matches = [directory / name for name in filenames if (directory / name).is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one export for {year}-{month:02d} in {directory}; found {matches}")
    return matches[0]

def load_month(path, year, month, *, history=False):
    names = pd.read_csv(path, nrows=0).columns
    calendar_fields = ["MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK"]
    fields = [c for c in SCHEDULE_FIELDS if c not in calendar_fields]
    fields += ["FL_DATE", TARGET, "CANCELLED", "DIVERTED"]
    fields += [c for c in calendar_fields if c in names]
    if not history:
        fields += ["DEP_TIME", "DEP_DELAY", "DEP_DEL15", "ARR_DELAY"]
    missing = set(fields) - set(names)
    if missing:
        raise ValueError(f"{path.name} missing required fields: {sorted(missing)}")
    numeric = set(fields) - {"OP_UNIQUE_CARRIER", "FL_DATE"}
    data = pd.read_csv(path, usecols=fields, dtype={name: "float32" for name in numeric})
    numeric_count = int(data[list(numeric)].count().sum())  # Source values only, before derived dates.
    dates = pd.to_datetime(data["FL_DATE"], errors="coerce", format="mixed")
    if not (dates.dt.year.eq(year) & dates.dt.month.eq(month)).all():
        raise ValueError(f"Unexpected year/month in {path.name}")
    derived = {"MONTH": dates.dt.month, "DAY_OF_MONTH": dates.dt.day,
               "DAY_OF_WEEK": dates.dt.dayofweek + 1}
    for name, values in derived.items():
        if name in data and not data[name].eq(values).all():
            raise ValueError(f"Calendar mismatch for {name} in {path.name}")
        data[name] = values.astype("float32")
    features = data[list(SCHEDULE_FIELDS)].rename(columns=SCHEDULE_FIELDS)
    for name in ("scheduled_departure", "scheduled_arrival"):
        features[name] = clock_minutes(features[name])
    features["departure_hour"] = features["scheduled_departure"] // 60
    features["arrival_hour"] = features["scheduled_arrival"] // 60
    features[TARGET] = data[TARGET]
    operated = data["CANCELLED"].eq(0) & data["DIVERTED"].eq(0)
    outcome = operated & data[TARGET].isin((0, 1))
    schedule_ok = features[SCHEDULE].notna().all(axis=1)
    usable = outcome & schedule_ok
    if not history:
        valid_arrival = data["ARR_DELAY"].notna()
        inconsistent = outcome & valid_arrival & data[TARGET].ne(data["ARR_DELAY"].ge(15).astype(int))
        if inconsistent.any():
            raise ValueError(f"Arrival label disagrees with arrival delay in {path.name}")
        flag = data["DEP_DEL15"]
        valid_departure = (clock_minutes(data["DEP_TIME"]).notna()
                           & np.isfinite(data["DEP_DELAY"]) & flag.isin((0, 1)))
        if (operated & valid_departure & flag.ne(data["DEP_DELAY"].ge(15).astype(int))).any():
            raise ValueError(f"Departure label disagrees with departure delay in {path.name}")
        features["departure_late"] = flag
        features["departure_delay"] = data["DEP_DELAY"]
        usable &= valid_departure & valid_arrival
    if not usable.any():
        raise ValueError(f"No usable flights in {path.name}")
    audit = dict(file=str(path.resolve()), year=year, month=month, rows=len(data),
                 numeric_values=numeric_count, cancelled_rows=int(data.CANCELLED.eq(1).sum()),
                 diverted_rows=int(data.DIVERTED.eq(1).sum()),
                 eligible_outcome_rows=int(outcome.sum()),
                 eligible_schedule_rows=int((outcome & schedule_ok).sum()),
                 evaluation_rows=int(usable.sum()), delayed=int(data.loc[usable, TARGET].sum()),
                 diverted_field=True)
    features = features.loc[usable].reset_index(drop=True)
    features[TARGET] = features[TARGET].astype("int8")
    print(f"{path.name}: {len(features):,} usable flights", flush=True)
    return features, audit

def build_model(*, logistic=False):
    if logistic:
        encoder = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), CATEGORIES),
        ], remainder=StandardScaler(), sparse_threshold=1.0)
        return make_pipeline(encoder, LogisticRegression(max_iter=1000, random_state=SEED))
    # Unknown levels are missing. Rare fitted airports share a frequency bucket.
    categorical = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=np.nan, max_categories=254,
        dtype=np.float32,
    )
    encoder = ColumnTransformer(
        [("categories", categorical, CATEGORIES)], remainder="passthrough",
    )
    classifier = HistGradientBoostingClassifier(
        categorical_features=list(range(len(CATEGORIES))), **MODEL_SETTINGS,
    )
    return make_pipeline(encoder, classifier)

def predict(model, rows, columns):
    return np.concatenate([
        model.predict_proba(rows.iloc[start:start + 100_000][columns])[:, 1]
        for start in range(0, len(rows), 100_000)
    ])

def select_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])

def row_metrics(labels, scores, threshold):
    alarms = scores >= threshold
    delayed = labels == 1
    tp = int(np.count_nonzero(alarms & delayed))
    fp = int(np.count_nonzero(alarms & ~delayed))
    fn = int(np.count_nonzero(~alarms & delayed))
    tn = len(labels) - tp - fp - fn
    return dict(
        flights=len(labels), delay_rate=float(labels.mean()), threshold=threshold,
        average_precision=float(average_precision_score(labels, scores)),
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
        accuracy=(tp + tn) / len(labels), warning_rate=(tp + fp) / len(labels),
        true_positives=tp, false_positives=fp, false_negatives=fn, true_negatives=tn,
    )

def evaluation_rows(labels, scores, thresholds):
    if np.unique(labels).size != 2:
        raise ValueError("Each evaluation split must have delayed and on-time flights")
    rows = []
    for name, values in scores.items():
        stage = "gate_departure" if name.startswith(("departure_", "gate_")) else "before_departure"
        rows.append(dict(model=name, prediction_time=stage, **row_metrics(labels, values, thresholds[name])))
    return rows
