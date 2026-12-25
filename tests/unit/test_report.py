"""Verify the comparison report using hand-computable paired errors."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neurafoil.report import write_comparison


class ReportTest(unittest.TestCase):
    def setUp(self) -> None:
        # Two seeds, two cases and two variants, with small numbers that are easy to check by
        # hand. Seed 43 comes before seed 42 on purpose, to prove that the code keeps the given
        # order.
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "results"
        self.names = ["second", "first"]
        self.differences = {
            "cp": np.array([[-1.0, 0.0], [-1.0, -1.0]]),
            "cf": np.array([[0.5, 0.0], [0.0, 0.5]]),
            "cl": np.array([[-3.0, -1.0], [0.5, 0.5]]),
            "cd": np.array([[-3.0, 1.0], [1.0, -1.0]]),
        }
        self.rows: list[dict[str, str | int | float]] = [
            {
                "split": "test",
                "seed": seed,
                "variant": variant,
                "grid": "chebyshev",
                "geometry_stats": "symmetric",
                "cd": cd,
                "cl": cl,
                "cp": cp,
                "cf": cf,
                "cp_peak": 0.0,
                "cd_p95": 4.0,
                "cd_high": 2.0,
            }
            for seed, variant, cp, cf, cl, cd in [
                (43, "cnn", 2, 0.5, 4, 3),
                (43, "self_attention", 1.5, 0.75, 2, 2),
                (42, "cnn", 2, 0.5, 4, 2),
                (42, "self_attention", 1, 0.75, 4.5, 2),
            ]
        ]

    def test_paired_statistics_preserve_seed_and_case_order(self) -> None:
        # Write the report and read all files back. Every number must be in the right place.
        write_comparison(self.folder, "test", self.rows, self.differences, self.names)
        for key, matrix in self.differences.items():
            with (self.folder / f"test_{key}.csv").open(encoding="utf-8", newline="") as stream:
                header, second, first = csv.reader(stream)
            self.assertEqual(header, ["case", "seed_43", "seed_42", f"mean_delta_{key}"])
            self.assertEqual([second[0], first[0]], self.names)
            actual_deltas = np.array([second[1:], first[1:]], dtype=float)
            np.testing.assert_array_equal(actual_deltas[:, :2], matrix.T)
            np.testing.assert_array_equal(actual_deltas[:, 2], matrix.mean(axis=0))
        with (self.folder / "test.csv").open(encoding="utf-8", newline="") as stream:
            actual = list(csv.DictReader(stream))
        self.assertEqual(actual, [{k: str(v) for k, v in row.items()} for row in self.rows])
        report = (self.folder / "test.md").read_text(encoding="utf-8")
        self.assertIn("[-1.00000000, +0.00000000]", report)
        self.assertIn("| Cp MAE | -0.75000000 | [-1.00000000, -0.50000000] |", report)
        self.assertIn("| Cf MAE | +0.25000000 | [+0.25000000, +0.25000000] |", report)
        self.assertIn("| 43 | -0.50000000 | +0.25000000 | -2.00000000 | -1.00000000 |", report)
        self.assertIn("minimum Cp over ξ ≤ 0.10", report)
        self.assertNotIn("Sensitivity", report)
        self.assertIn("| Cd MAE | 2.50000000 | 2.00000000 | -20.00% | 1 of 2 |", report)
        self.assertIn("12.5°", report)
        self.assertIn("n/a", report)

    def test_exploratory_metrics_are_a_complete_separate_section(self) -> None:
        from neurafoil.report import FIELD_METRICS

        for row in self.rows:
            row["cp_chord"] = 1.0
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            write_comparison(self.folder, "test", self.rows, self.differences, self.names)
        for row in self.rows:
            row.update(dict.fromkeys(FIELD_METRICS, 1.0))
        write_comparison(self.folder, "test", self.rows, self.differences, self.names)
        text = (self.folder / "test.md").read_text(encoding="utf-8")
        self.assertIn("## Exploratory field checks", text)
        self.assertIn("Cp MAE fell on 2 of 2 cases.", text)
        self.assertIn("Cf MAE fell on 0 of 2 cases.", text)

    def test_report_shows_when_one_seed_causes_an_improvement(self) -> None:
        # Lift gets better for seed 43 and worse for seed 42. The mean and the interval alone look
        # like a clear improvement.
        write_comparison(self.folder, "test", self.rows, self.differences, self.names)
        report = (self.folder / "test.md").read_text(encoding="utf-8")
        self.assertIn("| Cl MAE | 4.00000000 | 3.25000000 | -18.75% | 1 of 2 |", report)
        self.assertIn("| Cl MAE | -0.75000000 | [-1.25000000, -0.25000000] |", report)
        self.assertIn("| Seed | Δ Cp MAE | Δ Cf MAE | Δ Cl MAE | Δ Cd MAE |", report)
        self.assertIn("| 42 | -1.00000000 | +0.25000000 | +0.50000000 | +0.00000000 |", report)

    def test_identical_reruns_preserve_both_splits(self) -> None:
        # Writing the same report twice must change nothing, and must not touch the report of the
        # other split.
        self.folder.mkdir()
        (self.folder / "test.md").write_text("unchanged", encoding="utf-8")
        for row in self.rows:
            row["split"] = "val"
            del row["cd_high"]
        write_comparison(self.folder, "val", self.rows, self.differences, self.names)
        first = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        self.assertEqual(
            set(first),
            {"val.md", "val.csv", "val_cp.csv", "val_cf.csv", "val_cl.csv", "val_cd.csv", "test.md"},
        )
        self.assertEqual(first["test.md"], b"unchanged")
        self.assertNotIn("12.5°", first["val.md"].decode())
        write_comparison(self.folder, "val", self.rows, self.differences, self.names)
        self.assertEqual(first, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_conflicting_report_is_rejected_before_publishing_any_file(self) -> None:
        # If one old file is different, no new file may be written at all.
        self.folder.mkdir()
        existing = self.folder / "test_cp.csv"
        existing.write_text("previous result", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "test_cp.csv"):
            write_comparison(self.folder, "test", self.rows, self.differences, self.names)
        self.assertEqual(list(self.folder.iterdir()), [existing])
        self.assertEqual(existing.read_text(encoding="utf-8"), "previous result")

    def test_different_split_fingerprint_cannot_replace_identical_scores(self) -> None:
        # The scores are the same but come from different data. This must count as a different
        # report.
        for row in self.rows:
            row["split_sha256"] = "original"
        write_comparison(self.folder, "test", self.rows, self.differences, self.names)
        for row in self.rows:
            row["split_sha256"] = "different"
        with self.assertRaisesRegex(FileExistsError, "test.csv"):
            write_comparison(self.folder, "test", self.rows, self.differences, self.names)
        self.assertIn("original", (self.folder / "test.csv").read_text(encoding="utf-8"))

    def test_rejects_mixed_provenance_within_one_comparison(self) -> None:
        # Give only the last row a different value. Models with different origins must not be
        # compared.
        for key in ("split_sha256", "training_data_sha256", "loss", "cp_scale", "completed_epochs"):
            rows = [{**row, key: 1} for row in self.rows]
            rows[-1][key] = 2
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                write_comparison(self.folder, "test", rows, self.differences, self.names)
        self.assertFalse(self.folder.exists())

    def test_sensitivity_is_separate_from_accuracy_and_validation_only(self) -> None:
        # The nose bump results must be refused for the test split and get their own section for
        # validation.
        for row in self.rows:
            row.update(far_cp=0.001, far_cf=2e-8)
        with self.assertRaisesRegex(ValueError, "validation"):
            write_comparison(self.folder, "test", self.rows, self.differences, self.names)
        for row in self.rows:
            row["split"] = "val"
        write_comparison(self.folder, "val", self.rows, self.differences, self.names)
        report = (self.folder / "val.md").read_text(encoding="utf-8")
        diagnostic = report.split("## Sensitivity")[1]
        self.assertIn("ξ ≥ 0.70", diagnostic)
        self.assertIn("| 43 | cnn | 0.001 | 2e-08 |", diagnostic)
        self.assertNotIn("%", diagnostic)
        del self.rows[0]["far_cp"]
        with self.assertRaises(ValueError):
            write_comparison(self.folder, "val", self.rows, self.differences, self.names)

    def test_rejects_mismatched_results_before_writing(self) -> None:
        # Break one thing at a time in the rows or in the differences. Nothing may be written.
        for field, value in (
            ("seed", 42),
            ("variant", "cnn"),
            ("split", "val"),
            ("grid", "uniform"),
            ("cd", 6),
            ("cp", 0.25),
            ("cf", 0.5),
            ("cp_peak", float("nan")),
        ):
            rows = self.rows.copy()
            rows[1] = {**rows[1], field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                write_comparison(self.folder, "test", rows, self.differences, self.names)
        cd = self.differences["cd"]
        for values in (cd[:, :1], cd[::-1], np.full((2, 2), np.nan)):
            with self.assertRaises(ValueError):
                write_comparison(
                    self.folder, "test", self.rows, {**self.differences, "cd": values}, self.names
                )
        with self.assertRaises(ValueError):
            write_comparison(self.folder, "test", self.rows, self.differences, ["same", "same"])
        self.assertFalse(self.folder.exists())
