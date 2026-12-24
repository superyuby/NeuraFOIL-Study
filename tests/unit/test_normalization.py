"""Check reflection symmetry and target scales independently of PyTorch and the CFD data."""

import unittest

import numpy as np

from neurafoil.data.grid import CHEBYSHEV
from neurafoil.data.normalization import same_stats, target_scales, training_stats, validate_stats


class NormalizationTest(unittest.TestCase):
    def setUp(self) -> None:
        # Nearly constant lower surface at x=0, with a much more variable upper surface.
        y = np.zeros((2, 2, 200), dtype=np.float32)
        y[:, 0, 0] = [0.01, 0.05]
        y[:, 1, 0] = [-1e-6, 1e-6]
        self.train = {
            "station_grid": CHEBYSHEV,
            "x_le": np.array([-0.005, 0.001]),
            "airfoil_y": y,
            "flow_params": np.array([[0.1, 0.995, 0.5], [0.2, 0.98, 0.25]]),
            "cp": y * 10,
            "cf": y / 10,
            "coeffs": np.array([[0.5, 0.01], [0.8, 0.02]]),
        }

    def test_reflection_commutes_with_normalization(self) -> None:
        # Flip-then-scale and scale-then-flip must give the same result. Otherwise the network
        # would see mirrored airfoils in a different way from normal ones.
        stats = training_stats(self.train)
        mean = np.array(stats["airfoil_y_mean"])
        std = np.array(stats["airfoil_y_std"])
        y = self.train["airfoil_y"]
        original = (y - mean) / std
        reflected = (-y[:, ::-1] - mean) / std
        np.testing.assert_allclose(reflected, -original[:, ::-1], atol=1e-7)
        # At the nose, the scaled values must have mean 0 and spread 1. That is the goal of the
        # scaling. The other stations never change, so their spread is replaced by 1.
        leading_edge = np.concatenate((original, reflected))[:, :, 0]
        np.testing.assert_allclose(leading_edge.mean(axis=0), 0, atol=1e-7)
        np.testing.assert_allclose(leading_edge.std(axis=0), 1, atol=1e-7)
        np.testing.assert_array_equal(std[:, 1:], 1)

    def test_inputs_and_forces_include_both_orientations(self) -> None:
        # The flipped copies are included, so the sine of the angle and the lift must be centered
        # on 0.
        stats = training_stats(self.train)
        np.testing.assert_allclose(stats["x_le_range"], [-0.005, 0.001])
        np.testing.assert_allclose(stats["flow_mean"], [0, 0.9875, 0.375], atol=1e-8)
        np.testing.assert_allclose(stats["flow_std"], [np.sqrt(0.025), 0.0075, 0.125])
        np.testing.assert_allclose(stats["coeff_median"], [0, 0.015])
        np.testing.assert_allclose(stats["coeff_scale"], [0.65, 0.005])

    def test_field_reference_is_stationwise_but_scale_is_global(self) -> None:
        # The four pressure offsets have median 3, mean 4 and MAE 3 about the median.
        station = np.arange(len(CHEBYSHEV))
        self.train["cp"] = station + np.array([[0, 2], [4, 10]])[:, :, None]
        self.train["cf"] = -2 * station + np.array([[2, 2], [4, 4]])[:, :, None]
        stats = training_stats(self.train)
        np.testing.assert_array_equal(stats["cp_median"], station + 3)
        np.testing.assert_array_equal(stats["cf_median"], -2 * station + 3)
        self.assertEqual(stats["cp_scale"], 3.0)
        self.assertEqual(stats["cf_scale"], 1.0)
        self.assertEqual(set(target_scales(stats)), {"cp", "cf", "cl", "cd"})

    def test_median_reference_has_unit_mae_and_reflection_preserves_errors(self) -> None:
        # A model that always answers with the median must have an error of exactly 1 after
        # scaling. This is what gives the loss its meaning.
        stats = training_stats(self.train)
        for key, prefix in (("cp", "cp"), ("cf", "cf"), ("coeffs", "coeff")):
            values = self.train[key].astype(np.float64)
            center = np.asarray(stats[f"{prefix}_median"])
            scale = np.asarray(stats[f"{prefix}_scale"])
            normalized = (values - center) / scale
            reflected = values * [-1, 1] if key == "coeffs" else values[:, ::-1]
            mirrored = (reflected - center) / scale
            if key == "coeffs":
                np.testing.assert_allclose(mirrored, normalized * [-1, 1])
                np.testing.assert_allclose(np.abs(normalized).mean(axis=0), [1, 1])
            else:
                np.testing.assert_allclose(mirrored, normalized[:, ::-1])
                self.assertAlmostEqual(float(np.abs(normalized).mean()), 1, places=6)

    def test_zero_reference_error_has_no_valid_divisor(self) -> None:
        # If a target never changes, its typical error is 0, and we cannot divide by 0.
        for key, scale in (("cp", "cp_scale"), ("cf", "cf_scale"), ("coeffs", "coeff_scale")):
            constant = np.ones_like(self.train[key])
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, scale):
                training_stats({**self.train, key: constant})

    def test_statistics_survive_float32_round_trip(self) -> None:
        # Saving and loading must not change the statistics.
        stats = training_stats(self.train)
        saved = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}
        validate_stats(saved)
        self.assertTrue(same_stats(stats, saved))

    def test_invalid_statistics_cannot_reach_inference(self) -> None:
        # Break one entry at a time. The error must name the broken entry.
        stats = training_stats(self.train)
        for key, invalid in (
            ("coeff_scale", [np.nan, 1]),
            ("cf_scale", np.ones((2, 200))),
            ("cp_scale", -1.0),
            ("cp_median", np.ones((2, 200))),
            ("flow_mean", [0.1]),
            ("airfoil_y_mean", np.zeros((1, 200))),
            ("x_le_range", [0.001, -0.005]),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_stats({**stats, key: invalid})

    def test_rejects_mixed_scales_and_missing_statistics(self) -> None:
        # Change or remove one entry at a time. The comparison must notice it.
        stats = training_stats(self.train)
        for key in ("station_grid", "x_le_range", "flow_mean", "coeff_scale", "cf_median"):
            with self.subTest(key=key):
                altered = {**stats, key: np.asarray(stats[key]) + 0.1}
                self.assertFalse(same_stats(stats, altered))
                self.assertFalse(same_stats(stats, {k: v for k, v in stats.items() if k != key}))
