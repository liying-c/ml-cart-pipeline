import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import pandas as pd
from pandas.testing import assert_frame_equal

from ml_cart.config import TrialConfig
from ml_cart.data import normalize_passengers
from ml_cart.experiments import run_experiment
from ml_cart.features import encode_features
from ml_cart.plotting import render_report
from ml_cart.report_data import choose_parameters, classification_results, describe_passengers
from ml_cart.sampling import SamplePolicy, select_samples
from ml_cart.training import split_holdout, split_outer_holdout
from tests.samples import passengers, training_passengers


class ReportEvidenceTests(unittest.TestCase):
    def test_classification_metrics_have_known_denominators(self):
        result = classification_results([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.8, 0.2, 0.9])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        for name, value in result["metrics"].items():
            self.assertEqual(value, 0.75 if name == "auc" else 50.0)

    def test_selection_uses_validation_and_has_explicit_tie_breaks(self):
        table = pd.DataFrame([
            {"max_depth": 15, "min_samples_split": 5, "mean_acc_pct": 80.0},
            {"max_depth": 5, "min_samples_split": 5, "mean_acc_pct": 80.0},
            {"max_depth": 5, "min_samples_split": 25, "mean_acc_pct": 80.0},
        ])
        self.assertEqual(choose_parameters(table), (5, 25))
        table.loc[0, "mean_acc_pct"] = 81
        self.assertEqual(choose_parameters(table), (15, 5))

    def test_profiles_preserve_inputs_and_histogram_denominators(self):
        before = normalize_passengers(passengers())
        after = select_samples(before, SamplePolicy()).accepted
        unchanged = before.copy(deep=True)
        result = describe_passengers(before, after)
        assert_frame_equal(before, unchanged)
        for histogram in result["histograms"].values():
            self.assertEqual(sum(histogram["before_counts"]), histogram["before_n"])
            self.assertEqual(sum(histogram["after_counts"]), histogram["after_n"])
        for stage in ("before", "after"):
            rows = [row for row in result["categorical"] if row["stage"] == stage and row["variable"] == "Survived"]
            self.assertAlmostEqual(sum(row["percentage"] for row in rows), 100)

    def test_outer_test_is_disjoint_and_constant_across_inner_seeds(self):
        inputs = encode_features(normalize_passengers(training_passengers()))
        outer = split_outer_holdout(inputs.features, inputs.labels, TrialConfig(5, 5, 10))
        for seed in (10, 100, 1000):
            split = split_holdout(inputs.features, inputs.labels, TrialConfig(5, 5, seed))
            self.assertFalse(set(outer.test_x.index) & set(split.train_x.index))
            self.assertFalse(set(outer.test_x.index) & set(split.valid_x.index))
            self.assertEqual(set(outer.train_x.index), set(split.train_x.index) | set(split.valid_x.index))


class ReportWorkflowTests(unittest.TestCase):
    def test_saved_report_can_be_redrawn_without_source_or_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "invented.csv"
            training_passengers().to_csv(source, index=False)
            directory = run_experiment(source, depths=(3, 5), min_samples_splits=(5,),
                                       inner_seeds=(10, 100, 1000), output_dir=root / "experiment")
            bundle = json.loads((directory / "report.json").read_text())
            self.assertEqual(len(bundle["comparison"]), 2)
            self.assertEqual(bundle["final"]["train"]["rows"], 64)
            self.assertEqual(bundle["final"]["test"]["rows"], 16)
            source.unlink()
            with patch("ml_cart.experiments.fit_cart", side_effect=AssertionError("must not train")), patch("ml_cart.pipelines.fit_model", side_effect=AssertionError("must not train")), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                output = render_report(directory, font="DejaVu Sans")
            self.assertEqual(len(list((output / "figures").glob("*.png"))), 11)
            self.assertEqual(len(list((output / "figures").glob("*.svg"))), 11)
            self.assertTrue((output / "index.html").is_file())
            self.assertTrue((output / "slides.md").is_file())

    def test_invalid_search_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                run_experiment(root / "absent.csv", depths=(5, 5), output_dir=root / "output")
            self.assertFalse((root / "output").exists())
