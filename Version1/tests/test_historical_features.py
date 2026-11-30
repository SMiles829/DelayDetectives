"""Verify historical features cannot use current, future, or evaluation labels."""

import unittest
from datetime import timedelta

import numpy as np
import pandas as pd

from historical_features import FEATURE_COLUMNS, HistoryFeatures


def flights():
    return pd.DataFrame({
        "MONTH": [1, 1, 1, 1, 1, 1],
        "DAY_OF_MONTH": [1, 1, 2, 3, 4, 5],
        "OP_UNIQUE_CARRIER": ["AA", "BB", "AA", "AA", "BB", "AA"],
        "ORIGIN_AIRPORT_ID": [1, 3, 1, 1, 3, 1],
        "DEST_AIRPORT_ID": [2, 4, 3, 2, 4, 2],
        "ARR_DEL15": [1, 0, 0, 1, 0, 1],
    }, index=[50, 7, 98, 12, 31, 4])


class HistoryFeaturesTests(unittest.TestCase):
    def test_cold_start_and_exact_smoothed_past_rates(self):
        data = flights()
        result = HistoryFeatures(lag_days=2, smoothing=2, prior=0.2).fit_transform(data)
        self.assertEqual(result.columns.tolist(), FEATURE_COLUMNS)
        self.assertTrue(all(dtype == np.float32 for dtype in result.dtypes))
        # January 1 and 2 cannot yet use any labels under a two-day lag.
        for column in FEATURE_COLUMNS:
            expected = 0.2 if column.endswith("_RATE") else 0.0
            np.testing.assert_allclose(result.iloc[:3][column], expected)
        # January 3: global history is 1/2; AA and route 1->2 each have one delay.
        self.assertAlmostEqual(result.loc[12, "HIST_AIRLINE_RATE"], 2 / 3, places=6)
        self.assertAlmostEqual(result.loc[12, "HIST_ROUTE_RATE"], 2 / 3, places=6)
        self.assertAlmostEqual(result.loc[12, "HIST_AIRLINE_LOG_COUNT"], np.log(2), places=6)
        # Query AA on January 4: two AA flights, one delay; global rate is 1/3.
        query = data.loc[[12]].copy()
        query["DAY_OF_MONTH"] = 4
        result = HistoryFeatures(smoothing=2).fit(data).transform(query)
        self.assertAlmostEqual(result.iloc[0]["HIST_AIRLINE_RATE"], 5 / 12, places=6)
        self.assertAlmostEqual(result.iloc[0]["HIST_AIRLINE_LOG_COUNT"], np.log(3), places=6)

    def test_same_day_previous_day_and_future_outcomes_cannot_change_features(self):
        original = flights()
        expected = HistoryFeatures().fit_transform(original)
        for index, row in original.iterrows():
            changed = original.copy()
            # For a two-day lag, all labels on query day-1 or later are unavailable.
            unavailable = changed["DAY_OF_MONTH"] >= row["DAY_OF_MONTH"] - 1
            changed.loc[unavailable, "ARR_DEL15"] = 1 - changed.loc[unavailable, "ARR_DEL15"]
            actual = HistoryFeatures().fit_transform(changed)
            pd.testing.assert_series_equal(actual.loc[index], expected.loc[index])

    def test_unseen_entities_use_available_global_history_and_zero_count(self):
        history = HistoryFeatures().fit(flights().iloc[:3])
        query = flights().iloc[[3]].copy()
        query["DAY_OF_MONTH"] = 4
        query["OP_UNIQUE_CARRIER"] = "UNKNOWN"
        query["ORIGIN_AIRPORT_ID"] = 999
        query["DEST_AIRPORT_ID"] = 888
        result = history.transform(query)
        for column in FEATURE_COLUMNS:
            expected = 1 / 3 if column.endswith("_RATE") else 0.0
            self.assertAlmostEqual(result.iloc[0][column], expected, places=6)

    def test_unsorted_rows_preserve_original_order_and_duplicate_indices(self):
        data = flights()
        expected = HistoryFeatures().fit_transform(data)
        shuffled = data.iloc[[5, 0, 3, 1, 4, 2]]
        actual = HistoryFeatures().fit_transform(shuffled)
        pd.testing.assert_frame_equal(actual, expected.loc[shuffled.index])
        shuffled.index = [9, 9, 1, 1, 8, 8]
        duplicate_result = HistoryFeatures().fit_transform(shuffled)
        self.assertTrue(duplicate_result.index.equals(shuffled.index))
        np.testing.assert_allclose(duplicate_result.to_numpy(), actual.to_numpy())

    def test_evaluation_is_frozen_and_does_not_read_evaluation_labels(self):
        history = HistoryFeatures().fit(flights().iloc[:3])
        query = flights().iloc[3:].copy()
        query["MONTH"] = 9
        expected = history.transform(query)
        query["ARR_DEL15"] = "not even a valid label"
        pd.testing.assert_frame_equal(history.transform(query), expected)
        pd.testing.assert_frame_equal(history.transform(query.drop(columns="ARR_DEL15")), expected)
        query["MONTH"] = 12
        pd.testing.assert_frame_equal(history.transform(query), expected)
        self.assertEqual(history.training_rows_, 3)
        self.assertEqual(history.latest_history_date_, pd.Timestamp("2024-01-02"))

    def test_randomized_month_boundaries_match_independent_past_row_oracle(self):
        rng = np.random.default_rng(1847)
        calendar = pd.date_range("2024-01-01", periods=160)
        # Include January/February/March transitions and leap day explicitly.
        train_offsets = np.concatenate(([0, 30, 31, 58, 59, 60, 90], rng.integers(0, 91, 93)))
        train_dates = calendar[train_offsets]
        training = pd.DataFrame({
            "MONTH": train_dates.month,
            "DAY_OF_MONTH": train_dates.day,
            "OP_UNIQUE_CARRIER": rng.choice(["AA", "BB", "CC"], 100),
            "ORIGIN_AIRPORT_ID": rng.choice([10, 20, 30, 40], 100),
            "DEST_AIRPORT_ID": rng.choice([50, 60, 70, 80], 100),
            "ARR_DEL15": rng.integers(0, 2, 100),
        }, index=rng.permutation(100) * 5)
        query_offsets = np.concatenate((
            [0, 1, 2, 30, 31, 32, 58, 59, 60, 61, 62, 90, 91, 120],
            rng.integers(0, 150, 16),
        ))
        query_dates = calendar[query_offsets]
        queries = pd.DataFrame({
            "MONTH": query_dates.month,
            "DAY_OF_MONTH": query_dates.day,
            "OP_UNIQUE_CARRIER": rng.choice(["AA", "BB", "CC", "UNKNOWN"], 30),
            "ORIGIN_AIRPORT_ID": rng.choice([10, 20, 30, 40, 999], 30),
            "DEST_AIRPORT_ID": rng.choice([50, 60, 70, 80, 888], 30),
        }, index=rng.permutation(30) * 7)
        smoothing, prior = 7.5, 0.17
        actual = HistoryFeatures(lag_days=2, smoothing=smoothing, prior=prior).fit(training).transform(queries)
        expected = []
        groups = [
            ["OP_UNIQUE_CARRIER"], ["ORIGIN_AIRPORT_ID"], ["DEST_AIRPORT_ID"],
            ["ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID"],
        ]
        # Independent oracle: filter original flight rows for every query, without
        # daily aggregation, cumulative arrays, entity codes, or packed dates.
        for query_date, (_, query) in zip(query_dates, queries.iterrows()):
            cutoff = pd.Timestamp(query_date.date() - timedelta(days=2))
            past = training.loc[train_dates <= cutoff]
            global_rate = past["ARR_DEL15"].mean() if len(past) else prior
            row = []
            for keys in groups:
                matches = np.ones(len(past), dtype=bool)
                for key in keys:
                    matches &= past[key].to_numpy() == query[key]
                entity = past.loc[matches, "ARR_DEL15"]
                row.extend([
                    (entity.sum() + smoothing * global_rate) / (len(entity) + smoothing),
                    np.log1p(len(entity)),
                ])
            expected.append(row)
        self.assertTrue(actual.index.equals(queries.index))
        np.testing.assert_allclose(actual.to_numpy(), expected, rtol=2e-7, atol=1e-7)

    def test_invalid_configuration_labels_dates_and_missing_inputs_are_rejected(self):
        for kwargs in ({"lag_days": 0}, {"lag_days": 1.5}, {"smoothing": 0}, {"prior": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HistoryFeatures(**kwargs)
        with self.assertRaises(ValueError):
            HistoryFeatures().transform(flights())
        invalid_date = flights()
        invalid_date.loc[50, "DAY_OF_MONTH"] = 32
        with self.assertRaises(ValueError):
            HistoryFeatures().fit(invalid_date)
        invalid_label = flights()
        invalid_label.loc[50, "ARR_DEL15"] = np.nan
        with self.assertRaises(ValueError):
            HistoryFeatures().fit(invalid_label)
        with self.assertRaises(ValueError):
            HistoryFeatures().fit(flights().drop(columns="OP_UNIQUE_CARRIER"))


if __name__ == "__main__":
    unittest.main()
