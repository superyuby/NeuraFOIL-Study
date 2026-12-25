"""Numerical checks using small arrays with known errors in physical units."""

import unittest

import numpy as np

from neurafoil.data.naca import build_flow_params
from neurafoil.metrics import error_metrics, field_metrics, paired_interval


class MetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        # Five fake cases. The true values are all zero, so each prediction is also its own error,
        # which makes the expected results easy to work out.
        angles = [-13, -12.5, 0, 12.5, 13]
        self.cases: dict[str, np.ndarray] = {
            "station_grid": np.array([0.0, 0.1, 1.0]),
            "flow_params": np.stack([build_flow_params(a, 3e6) for a in angles]),
            "coeffs": np.zeros((5, 2)),
            "cp": np.zeros((5, 2, 3)),
            "cf": np.zeros((5, 2, 3)),
        }
        self.predictions = {
            "coeffs": np.array([[1, -2], [-3, 5], [0, -6], [2, 1], [4, 4]]),
            "cp": np.full((5, 2, 3), -0.5),
            "cf": np.full((5, 2, 3), 0.025),
        }

    def test_chord_weighting_integrates_absolute_residuals(self) -> None:
        self.cases.update(x_le=np.zeros(5), airfoil_y=np.zeros((5, 2, 3)))
        self.predictions["cp"][:] = [1.0, -1.0, 0.0]
        scores = field_metrics(self.predictions, self.cases)
        self.assertAlmostEqual(scores["cp_chord"], 0.55)
        self.assertAlmostEqual(scores["cf_chord"], 0.025)
        self.cases["station_grid"] = np.array([0.0, 0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "increasing"):
            field_metrics(self.predictions, self.cases)

    def test_integrated_forces_have_distinct_references(self) -> None:
        self.cases.update(x_le=np.zeros(5), airfoil_y=np.zeros((5, 2, 3)))
        self.cases["flow_params"][:] = build_flow_params(0, 3e6)
        self.cases["cp"][:, 1, :] = 1.0
        self.cases["coeffs"][:] = [1.1, 0.05]
        self.predictions["cp"][:] = self.cases["cp"]
        self.predictions["coeffs"] = np.tile([1.1, 0.06], (5, 1))
        scores = field_metrics(self.predictions, self.cases)
        self.assertAlmostEqual(scores["cl_pressure"], 0)
        self.assertAlmostEqual(scores["cl_from_cp"], 0.1)
        self.assertAlmostEqual(scores["cd_from_fields"], 0)
        self.assertAlmostEqual(scores["cd_gap"], 0.01)

    def test_physical_errors_preserve_case_order_and_exclude_boundary_angles(self) -> None:
        metrics, per_case = error_metrics(self.predictions, self.cases)
        # The lift and drag errors are the two columns of "coeffs" without their signs.
        np.testing.assert_array_equal(per_case["cl"], [1, 3, 0, 2, 4])
        np.testing.assert_array_equal(per_case["cd"], [2, 5, 6, 1, 4])
        self.assertAlmostEqual(metrics["cl"], 2)
        self.assertAlmostEqual(metrics["cd"], 3.6)
        self.assertAlmostEqual(metrics["cp"], 0.5)
        self.assertAlmostEqual(metrics["cf"], 0.025)
        self.assertAlmostEqual(metrics["cd_p95"], 5.8)
        # Only -13 and 13 degrees are steeper than 12.5, so this is the mean of 2 and 4. The cases
        # at exactly 12.5 degrees do not count.
        self.assertAlmostEqual(metrics["cd_high"], 3)

    def test_station_averages_and_suction_peaks_are_separate(self) -> None:
        # A peak can move to another station. The deep minimum aft of the
        # first tenth of the chord contributes only to the full field MAE.
        self.cases["cp"][:] = [[-3, -1, 0], [1, -2, 0]]
        self.predictions["cp"][:] = self.cases["cp"]
        self.predictions["cp"][2] = [[-1, -4, -15], [2, 1, 0]]
        self.predictions["cf"][3] = [[0, 0, 0], [1, 2, 3]]
        metrics, per_case = error_metrics(self.predictions, self.cases)
        np.testing.assert_array_equal(per_case["cp"], [0, 0, 4, 0, 0])
        np.testing.assert_allclose(per_case["cf"], [0.025, 0.025, 0.025, 1, 0.025])
        self.assertAlmostEqual(metrics["cp"], 0.8)
        self.assertAlmostEqual(metrics["cf"], 0.22)
        self.assertAlmostEqual(metrics["cp_peak"], (1 + 3) / (5 * 2))

    def test_rejects_missing_leading_edge(self) -> None:
        self.cases["station_grid"] = np.array([0.2, 0.5, 1.0])
        with self.assertRaisesRegex(ValueError, "leading edge"):
            error_metrics(self.predictions, self.cases)

    def test_no_high_angle_subset(self) -> None:
        # With all angles at 0, there are no steep cases, so the metric must be left out.
        self.cases["flow_params"][:] = build_flow_params(0, 3e6)
        metrics, _ = error_metrics(self.predictions, self.cases)
        self.assertNotIn("cd_high", metrics)

    def test_rejects_broadcasting_and_nonfinite_predictions(self) -> None:
        # The first array has only one case but would "stretch" to five without an error. The
        # second one contains NaN ("not a number").
        for bad in [np.zeros((1, 2, 3)), np.full((5, 2, 3), np.nan)]:
            with self.subTest(shape=bad.shape), self.assertRaisesRegex(ValueError, "cp"):
                error_metrics({**self.predictions, "cp": bad}, self.cases)

    def test_bootstrap_averages_seeds_before_resampling_cases(self) -> None:
        # The averages over the two seeds are -1, -1 and -1. Any random selection of equal numbers
        # has the same mean, so the interval has no width.
        #
        # Every case improves by 1 on average despite very different seed effects.
        interval = paired_interval([[-9, 3, 6], [7, -5, -8]])
        np.testing.assert_array_equal(interval, [-1, -1, -1])

    def test_two_case_interval_and_duplicate_seed_invariance(self) -> None:
        # Resampling two cases gives means -3, -1 or +1, with both extremes common.
        for repeats in (1, 4):
            np.testing.assert_array_equal(paired_interval([[-3, 1]] * repeats), [-1, -3, 1])

    def test_bootstrap_rejects_missing_case_or_seed_axes(self) -> None:
        # The input must be a table of [seeds, cases]. These are empty, one-dimensional or contain
        # NaN.
        for bad in (np.empty(0), np.empty((1, 0)), np.array([1, 2]), np.array([[np.nan]])):
            with self.subTest(data=bad), self.assertRaises(ValueError):
                paired_interval(bad)
