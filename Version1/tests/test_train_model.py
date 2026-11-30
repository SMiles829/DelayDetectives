"""Checks for temporal isolation, sampling, and evaluation helpers."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

import train_model
from train_model import (
    predict_in_batches,
    prepare_features,
    sample_training_data,
    select_threshold,
    split_monthly_files,
)


class TrainingDataTests(unittest.TestCase):
    def test_splits_use_exact_chronological_months(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            # Create in reverse order so filesystem order cannot determine splits.
            for month in range(12, 0, -1):
                (folder / f"flights_2024_{month:02d}.csv").touch()
            splits = split_monthly_files(folder)
            for name, months in (
                ("train", range(1, 9)),
                ("validation", range(9, 11)),
                ("test", range(11, 13)),
            ):
                self.assertEqual(
                    [path.name for path in splits[name]],
                    [f"flights_2024_{month:02d}.csv" for month in months],
                )
            all_paths = [path for paths in splits.values() for path in paths]
            self.assertEqual(len(set(all_paths)), 12)

    def test_missing_month_is_rejected_even_with_twelve_files(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for month in range(1, 12):
                (folder / f"flights_2024_{month:02d}.csv").touch()
            (folder / "flights_2024_13.csv").touch()
            with self.assertRaises((FileNotFoundError, ValueError)):
                split_monthly_files(folder)

    def test_sample_is_deterministic_capped_and_keeps_labels_aligned(self):
        frame = pd.DataFrame({
            "row_id": np.arange(160),
            "MONTH": np.repeat(np.arange(1, 9), 20),
            "ARR_DEL15": np.arange(160) % 2,
        })
        first = sample_training_data(frame, 64, random_state=42)
        second = sample_training_data(frame, 64, random_state=42)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), 64)
        self.assertEqual(first["row_id"].nunique(), 64)
        np.testing.assert_array_equal(first["ARR_DEL15"], first["row_id"] % 2)
        for sample_size in (0, 500):
            with self.subTest(sample_size=sample_size):
                sampled = sample_training_data(frame, sample_size, random_state=42)
                self.assertEqual(len(sampled), len(frame))
                self.assertEqual(set(sampled["row_id"]), set(frame["row_id"]))

    def test_feature_preparation_converts_times_and_excludes_outcomes(self):
        raw = pd.DataFrame({
            "MONTH": [1, 2, 3],
            "DAY_OF_MONTH": [1, 2, 3],
            "DAY_OF_WEEK": [1, 2, 3],
            "OP_UNIQUE_CARRIER": ["AA", "DL", "UA"],
            "ORIGIN_AIRPORT_ID": [1, 2, 3],
            "DEST_AIRPORT_ID": [4, 5, 6],
            "CRS_DEP_TIME": [5, 1230, 2359],
            "CRS_ARR_TIME": [100, 1450, 30],
            "CRS_ELAPSED_TIME": [55, 140, 31],
            "DISTANCE": [100, 500, 60],
            "ARR_DEL15": [0, 1, 0],
            "CANCELLED": [0, 0, 0],
            "DIVERTED": [0, 0, 0],
        })
        original = raw.copy(deep=True)
        features = prepare_features(raw)
        np.testing.assert_array_equal(features["DEP_MINUTES"], [5, 750, 1439])
        np.testing.assert_array_equal(features["ARR_MINUTES"], [60, 890, 30])
        self.assertFalse({
            "ARR_DEL15", "CANCELLED", "DIVERTED", "CRS_DEP_TIME", "CRS_ARR_TIME"
        }.intersection(features.columns))
        self.assertEqual(features.shape, (3, 10))
        pd.testing.assert_frame_equal(raw, original)


class EvaluationTests(unittest.TestCase):
    def test_threshold_maximizes_f1_with_tied_probabilities(self):
        labels = np.array([1, 1, 0, 0])
        probabilities = np.array([0.9, 0.7, 0.7, 0.1])
        threshold = select_threshold(labels, probabilities)
        optimum = max(
            f1_score(labels, probabilities >= candidate)
            for candidate in np.unique(probabilities)
        )
        self.assertAlmostEqual(f1_score(labels, probabilities >= threshold), optimum)
        self.assertAlmostEqual(threshold, 0.7)

    def test_equal_f1_prefers_highest_threshold(self):
        # Both 0.3 and 0.9 yield F1=2/3; 0.9 issues fewer warnings.
        labels = np.array([1, 0, 0, 1])
        probabilities = np.array([0.9, 0.8, 0.6, 0.3])
        self.assertAlmostEqual(select_threshold(labels, probabilities), 0.9)

    def test_batched_predictions_preserve_order_and_final_partial_batch(self):
        class ProbabilityModel:
            def __init__(self):
                self.batch_lengths = []

            def predict_proba(self, frame):
                self.batch_lengths.append(len(frame))
                positive = frame["score"].to_numpy()
                return np.column_stack([1 - positive, positive])

        features = pd.DataFrame(
            {"score": [0.8, 0.1, 0.6, 0.7, 0.2, 0.9, 0.3, 0.4]},
            index=[90, 10, 80, 40, 20, 70, 50, 30],
        )
        model = ProbabilityModel()
        actual = predict_in_batches(model, features, batch_size=3)
        np.testing.assert_allclose(actual, features["score"].to_numpy())
        self.assertEqual(model.batch_lengths, [3, 3, 2])


class ExperimentIsolationTests(unittest.TestCase):
    def test_memory_efficient_fit_matches_pipeline_internal_early_stopping(self):
        rng = np.random.RandomState(19)
        count = 600
        raw = pd.DataFrame({
            "MONTH": rng.randint(1, 9, count),
            "DAY_OF_MONTH": rng.randint(1, 29, count),
            "DAY_OF_WEEK": rng.randint(1, 8, count),
            "OP_UNIQUE_CARRIER": rng.choice(["AA", "DL", "UA"], count),
            "ORIGIN_AIRPORT_ID": rng.randint(100, 115, count),
            "DEST_AIRPORT_ID": rng.randint(200, 215, count),
            "CRS_DEP_TIME": rng.randint(0, 24, count) * 100,
            "CRS_ARR_TIME": rng.randint(0, 24, count) * 100,
            "CRS_ELAPSED_TIME": rng.randint(30, 300, count),
            "DISTANCE": rng.randint(100, 2000, count),
        }, index=np.arange(count) * 3 + 10)
        for column in raw.columns.difference(["OP_UNIQUE_CARRIER"]):
            raw[column] = raw[column].astype("float32")
        labels = pd.Series(
            rng.binomial(1, 0.15 + 0.25 * raw["OP_UNIQUE_CARRIER"].eq("AA")),
            index=raw.index,
        )
        features = prepare_features(raw)
        evaluation = features.iloc[:25].copy()
        evaluation.loc[evaluation.index[:3], "OP_UNIQUE_CARRIER"] = "UNSEEN"
        params = dict(max_iter=45, learning_rate=0.1, max_leaf_nodes=7,
                      min_samples_leaf=10, l2_regularization=0.5)
        with threadpool_limits(limits=1):
            for seed in (42, 13):
                with self.subTest(seed=seed):
                    standard = train_model.build_model(params, random_state=seed)
                    efficient = train_model.build_model(params, random_state=seed)
                    standard.fit(features, labels)
                    train_model.fit_model(efficient, features, labels)
                    np.testing.assert_allclose(
                        efficient.predict_proba(evaluation),
                        standard.predict_proba(evaluation), rtol=0, atol=1e-12,
                    )
                    left = efficient.named_steps["classifier"]
                    right = standard.named_steps["classifier"]
                    self.assertEqual(left.n_iter_, right.n_iter_)
                    np.testing.assert_allclose(left.validation_score_, right.validation_score_,
                                               rtol=0, atol=1e-12)

    def test_test_data_loads_only_after_search_and_selection_are_complete(self):
        events = []
        test_case = self

        class FakeModel:
            def __init__(self, quality):
                self.quality = quality
                self.named_steps = {"classifier": SimpleNamespace(n_iter_=1)}

            def fit(self, features, labels):
                test_case.assertTrue(features["MONTH"].between(1, 8).all())
                test_case.assertFalse(any(event == "load_test" for event in events))
                events.append(f"fit_{self.quality}")
                return self

            def predict_proba(self, features):
                scores = ([0.9, 0.1, 0.8, 0.2] if self.quality == "best"
                          else [0.1, 0.9, 0.2, 0.8])
                positive = np.array(scores)[features["DAY_OF_MONTH"].to_numpy() - 1]
                return np.column_stack([1 - positive, positive])

        def fake_build_model(params=None, *, logistic=False, random_state=42):
            return FakeModel("logistic" if logistic else params.get("quality", "reference"))

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for month in range(1, 13):
                (folder / f"flights_2024_{month:02d}.csv").touch()
            output = folder / "results"

            def fake_load_clean_data(files):
                months = [int(path.stem.rsplit("_", 1)[1]) for path in files]
                if months == [11, 12]:
                    # This check runs at the moment test records would first be read.
                    self.assertEqual(events, [
                        "load_train", "load_validation", "fit_logistic",
                        "fit_reference", "fit_weak", "fit_best",
                    ])
                    selection = json.loads((output / "selection.json").read_text())
                    self.assertEqual(selection["selected"]["Model"], "candidate_best")
                    self.assertAlmostEqual(selection["selected"]["Threshold"], 0.8)
                    self.assertEqual(len(pd.read_csv(output / "validation_results.csv")), 4)
                    events.append("load_test")
                else:
                    events.append("load_train" if months == list(range(1, 9))
                                  else "load_validation")
                frames = []
                for month in months:
                    frame = pd.DataFrame({
                        "MONTH": month, "DAY_OF_MONTH": [1, 2, 3, 4],
                        "DAY_OF_WEEK": [1, 2, 3, 4], "OP_UNIQUE_CARRIER": "AA",
                        "ORIGIN_AIRPORT_ID": 1, "DEST_AIRPORT_ID": 2,
                        "CRS_DEP_TIME": 1200, "CRS_ARR_TIME": 1300,
                        "CRS_ELAPSED_TIME": 60, "DISTANCE": 300,
                        "ARR_DEL15": [1, 0, 1, 0],
                    })
                    frames.append(frame)
                return pd.concat(frames, ignore_index=True)

            args = SimpleNamespace(
                data_dir=folder, output_dir=output, train_samples=24,
                reference_samples=16, seed=42, batch_size=3, threads=1,
            )
            configs = [("candidate_weak", {"quality": "weak"}),
                       ("candidate_best", {"quality": "best"})]
            with (
                patch.object(train_model, "load_clean_data", side_effect=fake_load_clean_data),
                patch.object(train_model, "build_model", side_effect=fake_build_model),
                patch.object(train_model, "SEARCH_CONFIGS", configs),
                patch.object(train_model, "select_threshold", wraps=select_threshold) as select,
            ):
                results = train_model.run_experiment(args)
            self.assertEqual(select.call_count, 4)  # No threshold optimization on test data.
            self.assertEqual(events[-1], "load_test")
            self.assertEqual(set(results["Model"]), {"reference_original_settings", "candidate_best"})
            self.assertEqual(len(results), 4)
            self.assertTrue((output / "final_test_results.csv").is_file())


if __name__ == "__main__":
    unittest.main()
