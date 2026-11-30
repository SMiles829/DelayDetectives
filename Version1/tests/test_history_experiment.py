"""Verify a fair paired experiment and isolate evaluation labels from history."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import train_history_model as experiment
import train_model
from historical_features import FEATURE_COLUMNS


def monthly_frame(month, count=24):
    rows = np.arange(count)
    return pd.DataFrame({
        "MONTH": month, "DAY_OF_MONTH": rows % 24 + 1,
        "DAY_OF_WEEK": rows % 7 + 1,
        "OP_UNIQUE_CARRIER": np.where(rows % 2 == 0, "AA", "DL"),
        "ORIGIN_AIRPORT_ID": 100 + rows % 3, "DEST_AIRPORT_ID": 200 + rows % 5,
        "CRS_DEP_TIME": (rows % 24) * 100, "CRS_ARR_TIME": ((rows + 2) % 24) * 100,
        "CRS_ELAPSED_TIME": 120, "DISTANCE": 500,
        "ARR_DEL15": (rows % 2 == 0).astype(int), "CANCELLED": 0, "DIVERTED": 0,
    })


def arguments(folder, sample_size=40):
    return SimpleNamespace(
        data_dir=folder, output_dir=folder / "results", train_samples=sample_size,
        seed=42, history_lag_days=2, smoothing=50.0, batch_size=7, threads=1,
    )


class HistoryExperimentTests(unittest.TestCase):
    def test_training_availability_excludes_august_31_and_preserves_row_order(self):
        frame = monthly_frame(8, 5)
        frame["MONTH"] = [8, 1, 8, 7, 8]
        frame["DAY_OF_MONTH"] = [31, 2, 30, 31, 29]
        frame.index = [999, 15, 70, 200, 3]
        original = frame.copy(deep=True)
        eligible = experiment.available_training_rows(frame, lag_days=2)
        pd.testing.assert_frame_equal(eligible, frame.iloc[[1, 2, 3, 4]])
        pd.testing.assert_frame_equal(frame, original)
        # The boundary follows the configured lag, rather than a fixed day filter.
        pd.testing.assert_frame_equal(
            experiment.available_training_rows(frame, lag_days=1), frame,
        )
        pd.testing.assert_frame_equal(
            experiment.available_training_rows(frame, lag_days=3), frame.iloc[[1, 3, 4]],
        )

    def test_add_history_rejects_misaligned_rows(self):
        flights = monthly_frame(1, 3)
        history = pd.DataFrame(0.2, index=[2, 1, 0], columns=FEATURE_COLUMNS)
        with self.assertRaisesRegex(ValueError, "not aligned"):
            experiment.add_history(flights, history)

    def test_paired_models_share_sample_and_freeze_history_before_testing(self):
        events, model_inputs, build_calls, history_inputs = [], {}, [], []
        test_case = self

        def historical_values(frame):
            # Values identify the source row independently of shuffled sample order.
            marker = frame["MONTH"] * 100 + frame["DAY_OF_MONTH"]
            return pd.DataFrame({column: marker for column in FEATURE_COLUMNS}, index=frame.index)

        class FakeHistory:
            def __init__(self, lag_days, smoothing):
                test_case.assertEqual((lag_days, smoothing), (2, 50.0))

            def fit_transform(self, frame):
                test_case.assertEqual(set(frame["MONTH"]), set(range(1, 9)))
                test_case.assertEqual(frame.loc[frame["MONTH"].eq(8), "DAY_OF_MONTH"].max(), 30)
                test_case.assertNotIn("fit_history", events)
                events.append("fit_history")
                history_inputs.append(frame.copy())
                return historical_values(frame)

            def transform(self, frame):
                test_case.assertEqual(len(history_inputs), 1)
                test_case.assertTrue(set(frame["MONTH"]) in ({9, 10}, {11, 12}))
                events.append("transform_validation" if frame["MONTH"].min() == 9 else "transform_test")
                return historical_values(frame)

        class FakeModel:
            def __init__(self, with_history):
                self.name = "with_history" if with_history else "schedule_only"
                self.early_stopping = None

            def set_params(self, **params):
                test_case.assertEqual(params, {"classifier__early_stopping": False})
                self.early_stopping = params["classifier__early_stopping"]
                return self

            def fit(self, features, labels):
                test_case.assertIs(self.early_stopping, False)
                test_case.assertTrue(features["MONTH"].between(1, 8).all())
                test_case.assertFalse((features["MONTH"].eq(8) & features["DAY_OF_MONTH"].eq(31)).any())
                test_case.assertNotIn("load_test", events)
                model_inputs[self.name] = (features.copy(), labels.copy())
                if self.name == "with_history":
                    schedule, schedule_labels = model_inputs["schedule_only"]
                    pd.testing.assert_frame_equal(features[schedule.columns], schedule)
                    pd.testing.assert_series_equal(labels, schedule_labels)
                    for column in FEATURE_COLUMNS:
                        np.testing.assert_array_equal(
                            features[column], features["MONTH"] * 100 + features["DAY_OF_MONTH"],
                        )
                events.append(f"fit_{self.name}")
                return self

            def predict_proba(self, features):
                delayed = features["DAY_OF_MONTH"].to_numpy() % 2 == 1
                scores = np.where(delayed, 0.9, 0.1)
                if self.name == "with_history":
                    scores = 1 - scores  # The reference must remain eligible to win.
                return np.column_stack([1 - scores, scores])

        def fake_build(params, *, random_state, extra_numerical_features):
            build_calls.append((params.copy(), random_state, list(extra_numerical_features)))
            return FakeModel(bool(extra_numerical_features))

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            args = arguments(folder)
            for month in range(1, 13):
                (folder / f"flights_2024_{month:02d}.csv").touch()

            def fake_load(files):
                months = [int(path.stem.rsplit("_", 1)[1]) for path in files]
                if months == [11, 12]:
                    self.assertEqual(events, [
                        "load_train", "fit_history", "load_validation", "transform_validation",
                        "fit_schedule_only", "fit_with_history",
                    ])
                    selection = json.loads((args.output_dir / "selection.json").read_text())
                    self.assertEqual(selection["selected"]["Model"], "schedule_only")
                    self.assertFalse(selection["early_stopping"])
                    self.assertEqual(selection["training_label_cutoff"], "2024-08-30")
                    self.assertEqual(selection["training_counts"], {
                        "before_embargo": 194, "available": 193,
                        "excluded_by_embargo": 1, "sample": 40,
                    })
                    self.assertEqual(len(selection["validation_models"]), 2)
                    self.assertEqual(len(pd.read_csv(args.output_dir / "validation_results.csv")), 2)
                    events.append("load_test")
                else:
                    events.append("load_train" if months == list(range(1, 9)) else "load_validation")
                frame = pd.concat([monthly_frame(month) for month in months], ignore_index=True)
                if months == list(range(1, 9)):
                    boundary = monthly_frame(8, 2)
                    boundary["DAY_OF_MONTH"] = [30, 31]
                    frame = pd.concat([frame, boundary], ignore_index=True)
                frame.index = frame.index * 3 + 101
                return frame

            with (
                patch.object(experiment, "HistoryFeatures", FakeHistory),
                patch.object(experiment, "load_clean_data", side_effect=fake_load),
                patch.object(experiment, "build_model", side_effect=fake_build),
                patch.object(train_model, "select_threshold", wraps=train_model.select_threshold) as select,
                redirect_stdout(io.StringIO()),
            ):
                results = experiment.run_experiment(args)
            self.assertEqual(select.call_count, 2)  # Validation only, once per model.
            self.assertEqual(events[-2:], ["load_test", "transform_test"])
            self.assertEqual(len(history_inputs), 1)
            self.assertEqual(len(history_inputs[0]), 8 * 24 + 1)
            self.assertEqual(len(model_inputs["schedule_only"][0]), 40)
            self.assertEqual(build_calls[0][:2], build_calls[1][:2])
            self.assertEqual(build_calls[0][0], train_model.ORIGINAL_PARAMS)
            self.assertEqual(build_calls[0][2], [])
            self.assertEqual(build_calls[1][2], list(FEATURE_COLUMNS))
            self.assertEqual(set(results.loc[results["Selected"], "Model"]), {"schedule_only"})
            self.assertEqual(len(results), 4)

    def test_real_history_and_models_complete_twelve_month_smoke_run(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for month in range(1, 13):
                monthly_frame(month).to_csv(folder / f"flights_2024_{month:02d}.csv", index=False)
            args = arguments(folder, sample_size=128)
            params = dict(train_model.ORIGINAL_PARAMS, max_iter=5, min_samples_leaf=5)
            with (
                patch.object(experiment, "ORIGINAL_PARAMS", params),
                threadpool_limits(limits=1),
                redirect_stdout(io.StringIO()),
            ):
                results = experiment.run_experiment(args)
            self.assertEqual(len(results), 4)
            self.assertEqual(set(results["Training Samples"]), {128})
            self.assertEqual(set(results["Test Samples"]), {48})
            self.assertEqual(set(results["Model"]), {"schedule_only", "with_history"})
            self.assertTrue(np.isfinite(results[["Average Precision", "F1", "Precision", "Recall"]]).all().all())
            selection = json.loads((args.output_dir / "selection.json").read_text())
            self.assertEqual(selection["history_features"], list(FEATURE_COLUMNS))
            self.assertEqual(selection["training_counts"], {
                "before_embargo": 192, "available": 192,
                "excluded_by_embargo": 0, "sample": 128,
            })
            self.assertFalse(selection["early_stopping"])
            self.assertTrue((args.output_dir / "final_test_results.csv").is_file())


if __name__ == "__main__":
    unittest.main()
