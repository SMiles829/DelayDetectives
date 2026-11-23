"""Past-only delay-rate features, with a frozen training-history snapshot.

The data has flight dates but no outcome-publication timestamps. ``lag_days=2``
therefore assumes a flight's arrival-delay label is available two calendar days
after its flight date. It excludes the query date and the preceding day. This is
an explicit availability assumption, not proof of real-time label availability.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


GROUPS = {
    "AIRLINE": ["OP_UNIQUE_CARRIER"],
    "ORIGIN": ["ORIGIN_AIRPORT_ID"],
    "DEST": ["DEST_AIRPORT_ID"],
    "ROUTE": ["ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID"],
}
FEATURE_COLUMNS = [
    column
    for group in GROUPS
    for column in (f"HIST_{group}_RATE", f"HIST_{group}_LOG_COUNT")
]
DATE_COLUMNS = ["MONTH", "DAY_OF_MONTH"]
ENTITY_COLUMNS = ["OP_UNIQUE_CARRIER", "ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID"]
# All dates belong to leap year 2024, whose day offsets fit inside this stride.
DAY_STRIDE = 512


def _entity_index(frame, keys):
    if len(keys) == 1:
        return pd.Index(frame[keys[0]])
    return pd.MultiIndex.from_frame(frame[keys])


def _flight_days(frame):
    required = DATE_COLUMNS + ENTITY_COLUMNS
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Missing history input columns: {', '.join(missing)}")
    if frame[required].isna().any().any():
        raise ValueError("History dates and entity identifiers must not be missing")
    dates = frame[DATE_COLUMNS]
    if (dates % 1 != 0).any().any():
        raise ValueError("History dates must use integer month and day values")
    try:
        timestamps = pd.to_datetime({
            "year": np.full(len(frame), 2024),
            "month": frame["MONTH"].to_numpy(),
            "day": frame["DAY_OF_MONTH"].to_numpy(),
        }, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid 2024 flight dates") from error
    return (timestamps - pd.Timestamp("2024-01-01")).dt.days.to_numpy(dtype=np.int64)


@dataclass
class _HistoryTable:
    entities: pd.Index
    packed_days: np.ndarray
    cumulative_counts: np.ndarray
    cumulative_delays: np.ndarray

    def lookup(self, frame, keys, cutoffs):
        codes = self.entities.get_indexer(_entity_index(frame, keys))
        queries = codes * DAY_STRIDE + cutoffs
        positions = np.searchsorted(self.packed_days, queries, side="right") - 1
        safe_positions = np.maximum(positions, 0)
        # A predecessor in a different entity is not history for this flight.
        valid = (codes >= 0) & (positions >= 0)
        valid &= self.packed_days[safe_positions] // DAY_STRIDE == codes
        counts = np.where(valid, self.cumulative_counts[safe_positions], 0)
        delays = np.where(valid, self.cumulative_delays[safe_positions], 0)
        return counts, delays


class HistoryFeatures:
    """Encode completed-flight history without consuming evaluation labels.

``fit_transform`` computes each training row from records whose dates are at
least ``lag_days`` earlier. ``transform`` uses only the fitted training snapshot;
September-December outcomes cannot update it. Unseen entities fall back to the
global rate available at the same date cutoff, or the fixed prior at cold start.
    """

    def __init__(self, lag_days=2, smoothing=50, prior=0.2):
        if isinstance(lag_days, bool) or not isinstance(lag_days, (int, np.integer)) or lag_days < 1:
            raise ValueError("lag_days must be a positive integer")
        if not np.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be positive and finite")
        if not np.isfinite(prior) or not 0 <= prior <= 1:
            raise ValueError("prior must be between zero and one")
        self.lag_days = int(lag_days)
        self.smoothing = float(smoothing)
        self.prior = float(prior)

    def fit(self, frame):
        days = _flight_days(frame)
        if frame.empty:
            raise ValueError("Cannot fit history on an empty dataset")
        if "ARR_DEL15" not in frame or not frame["ARR_DEL15"].isin([0, 1]).all():
            raise ValueError("Fitted history requires binary, nonmissing ARR_DEL15 labels")
        data = frame[ENTITY_COLUMNS].copy()
        data["_day"] = days
        data["_delay"] = frame["ARR_DEL15"].to_numpy(dtype=np.int64)
        global_daily = data.groupby("_day", sort=True)["_delay"].agg(["count", "sum"])
        self._global_days = global_daily.index.to_numpy(dtype=np.int64)
        self._global_counts = global_daily["count"].cumsum().to_numpy(dtype=np.int64)
        self._global_delays = global_daily["sum"].cumsum().to_numpy(dtype=np.int64)
        tables = {}
        for name, keys in GROUPS.items():
            # Aggregate before the cumulative sum: no record can observe another
            # flight's outcome from its own date, regardless of input row order.
            daily = data.groupby(keys + ["_day"], sort=True, observed=True)["_delay"].agg(["count", "sum"])
            cumulative = daily.groupby(level=list(range(len(keys))), sort=False).cumsum()
            daily_keys = daily.index.to_frame(index=False)
            entities = _entity_index(daily_keys, keys).drop_duplicates()
            codes = entities.get_indexer(_entity_index(daily_keys, keys))
            packed_days = codes * DAY_STRIDE + daily_keys["_day"].to_numpy(dtype=np.int64)
            # groupby sorts entity keys and dates, while entities retain that order.
            tables[name] = _HistoryTable(
                entities, packed_days,
                cumulative["count"].to_numpy(dtype=np.int64),
                cumulative["sum"].to_numpy(dtype=np.int64),
            )
        self._tables = tables
        self.training_rows_ = len(frame)
        self.latest_history_date_ = pd.Timestamp(datetime(2024, 1, 1) + timedelta(days=int(days.max())))
        return self

    def transform(self, frame):
        if not hasattr(self, "_tables"):
            raise ValueError("Fit history before transforming flights")
        cutoffs = _flight_days(frame) - self.lag_days
        positions = np.searchsorted(self._global_days, cutoffs, side="right") - 1
        safe_positions = np.maximum(positions, 0)
        global_rates = np.where(
            positions >= 0,
            self._global_delays[safe_positions] / self._global_counts[safe_positions],
            self.prior,
        )
        output = {}
        for name, keys in GROUPS.items():
            counts, delays = self._tables[name].lookup(frame, keys, cutoffs)
            rates = (delays + self.smoothing * global_rates) / (counts + self.smoothing)
            output[f"HIST_{name}_RATE"] = rates.astype(np.float32)
            output[f"HIST_{name}_LOG_COUNT"] = np.log1p(counts).astype(np.float32)
        return pd.DataFrame(output, index=frame.index, columns=FEATURE_COLUMNS)

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)
