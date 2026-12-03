import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal

from ml_cart.cli import main
from ml_cart.data import normalize_passengers, validate_passengers
from ml_cart.features import encode_features
from ml_cart.pipelines import preparation_report, prepare_dataset, run_trial
from ml_cart.sampling import SamplePolicy, select_samples
from tests.samples import passengers, training_passengers


class DataContractTests(unittest.TestCase):
    def test_normalization_is_non_mutating_and_idempotent(self):
        raw = passengers()
        before = raw.copy(deep=True)
        normalized = normalize_passengers(raw)
        assert_frame_equal(raw, before)
        assert_frame_equal(normalized, normalize_passengers(normalized))
        self.assertEqual(normalized.loc[0, "Sex"], "female")
        self.assertEqual(normalized.loc[0, "Embarked"], "S")
        self.assertEqual(normalized.loc[0, "Survived"], "yes")
        self.assertEqual(len(normalized), len(raw))
        normalized.loc[0, "Age"] = 99
        assert_frame_equal(raw, before)

    def test_null_age_and_fare_are_valid_source_data(self):
        normalized = normalize_passengers(passengers())
        before = normalized.copy(deep=True)
        report = validate_passengers(normalized)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.missing_values["Age"], 2)
        self.assertEqual(report.missing_values["Fare"], 2)
        assert_frame_equal(normalized, before)

    def test_invalid_token_is_not_converted_to_missing(self):
        raw = passengers().astype({"Age": "object"})
        raw.loc[3, "Age"] = "unknown-token"
        normalized = normalize_passengers(raw)
        self.assertEqual(normalized.loc[3, "Age"], "unknown-token")
        report = validate_passengers(normalized)
        self.assertIn(("Age", "not_numeric", (3,)), [
            (issue.column, issue.rule, issue.row_positions) for issue in report.issues
        ])

    def test_invalid_values_are_reported_even_on_rows_with_missing_age(self):
        raw = passengers()
        raw.loc[1, "Sex"] = "unrecognized"
        report = validate_passengers(normalize_passengers(raw))
        self.assertFalse(report.is_valid)
        self.assertEqual(report.issues[0].row_positions, (1,))
        with self.assertRaisesRegex(ValueError, "unknown_category"):
            report.require_valid()

    def test_numeric_and_required_field_constraints(self):
        for column, value, rule in (
            ("Age", -1, "negative"),
            ("Fare", float("inf"), "not_finite"),
            ("SibSp", 1.5, "not_integer"),
            ("Survived", None, "required"),
        ):
            with self.subTest(column=column, rule=rule):
                raw = passengers().astype({column: "object"})
                raw.loc[0, column] = value
                report = validate_passengers(normalize_passengers(raw))
                self.assertIn(rule, [issue.rule for issue in report.issues])

    def test_structural_problems_are_reported(self):
        missing = passengers().drop(columns="Age")
        self.assertEqual(validate_passengers(normalize_passengers(missing)).missing_columns, ("Age",))
        duplicated = pd.concat([passengers(), passengers()[["Age"]]], axis=1)
        self.assertEqual(validate_passengers(normalize_passengers(duplicated)).duplicate_columns, ("Age",))
        self.assertFalse(validate_passengers(normalize_passengers(passengers().iloc[:0])).is_valid)


class SampleOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.data = normalize_passengers(passengers())

    def test_selection_partitions_rows_and_keeps_all_reasons(self):
        selection = select_samples(self.data, SamplePolicy())
        self.assertEqual(selection.accepted.index.tolist(), [0, 4])
        self.assertEqual(selection.excluded.index.tolist(), [1, 2, 3])
        self.assertEqual(len(selection.accepted) + len(selection.excluded), len(self.data))
        self.assertFalse(set(selection.accepted.index) & set(selection.excluded.index))
        self.assertEqual(selection.exclusions[-1].reasons, ("missing:Age", "missing:Fare"))
        self.assertEqual(len(selection.exclusions), 3)

    def test_policy_order_and_output_mutation_do_not_change_other_experiments(self):
        before = self.data.copy(deep=True)
        strict = SamplePolicy()
        permissive = SamplePolicy("require_fare_only", ("Fare",))
        first = select_samples(self.data, strict)
        second = select_samples(self.data, permissive)
        assert_frame_equal(second.accepted, select_samples(self.data, permissive).accepted)
        assert_frame_equal(first.accepted, select_samples(self.data, strict).accepted)
        first.accepted.loc[0, "Age"] = 99
        first.excluded.loc[1, "Fare"] = 999
        assert_frame_equal(self.data, before)
        self.assertEqual(second.accepted.loc[0, "Age"], 34)
        self.assertEqual(second.accepted.loc[1, "Fare"], 9)

    def test_positions_do_not_depend_on_dataframe_index_labels(self):
        self.data.index = ["a", "a", "b", "b", "c"]
        selection = select_samples(self.data, SamplePolicy())
        self.assertEqual([entry.row_position for entry in selection.exclusions], [1, 2, 3])
        self.assertEqual(selection.accepted.index.tolist(), ["a", "c"])

    def test_unknown_policy_column_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "不存在"):
            select_samples(self.data, SamplePolicy("invalid", ("Unknown",)))

    def test_feature_schema_is_fixed_and_inputs_remain_unchanged(self):
        accepted = select_samples(self.data, SamplePolicy()).accepted
        before = accepted.copy(deep=True)
        encoded = encode_features(accepted)
        self.assertEqual(encoded.features.columns.tolist(), [
            "Age", "SibSp", "Parch", "Fare", "Pclass_1", "Pclass_2", "Pclass_3",
            "Sex_female", "Sex_male", "Embarked_C", "Embarked_Q", "Embarked_S",
        ])
        self.assertEqual(encoded.features["Pclass_2"].tolist(), [0, 0])
        self.assertEqual(encoded.labels.tolist(), [1, 0])
        assert_frame_equal(accepted, before)
        encoded.features.loc[0, "Age"] = 99
        encoded.labels.loc[0] = 0
        assert_frame_equal(accepted, before)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "invented.csv"

    def test_preparation_reports_quality_without_training(self):
        passengers().to_csv(self.source, index=False)
        with patch("ml_cart.pipelines.fit_model", side_effect=AssertionError("must not train")):
            prepared = prepare_dataset(self.source)
        report = preparation_report(prepared)
        self.assertTrue(report["quality"]["is_valid"])
        self.assertEqual(report["selection"]["accepted_rows"], 2)
        self.assertEqual(report["selection"]["excluded_rows"], 3)

    def test_invalid_source_never_reaches_sample_selection(self):
        raw = passengers()
        raw.loc[1, "Sex"] = "invalid"
        raw.to_csv(self.source, index=False)
        with patch("ml_cart.pipelines.select_samples", side_effect=AssertionError("must not select")):
            prepared = prepare_dataset(self.source)
        self.assertIsNone(prepared.selection)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                main(["prepare", "--data", str(self.source), "--output-dir", str(self.root / "output")])
        self.assertEqual(error.exception.code, 2)
        report = json.loads((self.root / "output/preparation.json").read_text())
        self.assertFalse(report["quality"]["is_valid"])
        self.assertIsNone(report["selection"])

    def test_duplicate_csv_headers_reach_the_quality_gate(self):
        duplicated = pd.concat([passengers(), passengers()[["Age"]]], axis=1)
        duplicated.to_csv(self.source, index=False)
        prepared = prepare_dataset(self.source)
        self.assertEqual(prepared.quality.duplicate_columns, ("Age",))
        self.assertIsNone(prepared.selection)

    def test_repeated_training_has_no_shared_model_state(self):
        training_passengers().to_csv(self.source, index=False)
        arguments = dict(depth=5, min_samples_split=5, outer_seed=10, inner_seed=100, model_seed=4)
        first = run_trial(self.source, **arguments)
        second = run_trial(self.source, **arguments)
        self.assertEqual(first, second)
        self.assertEqual(first["counts"], {"outer_train": 64, "train": 51, "validation": 13, "test": 16})


if __name__ == "__main__":
    unittest.main()
