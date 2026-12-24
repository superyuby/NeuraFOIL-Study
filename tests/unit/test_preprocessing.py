"""Numerical checks for sampling and signed wall forces."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from neurafoil.data.grid import CHEBYSHEV, UNIFORM, chebyshev_grid, physical_stations, validate_grid
from neurafoil.data.io import read_cases, read_manifest
from neurafoil.data.naca import generate_naca_geometry, generate_naca_sample


# Tests for the 200 stations and for the airfoil shapes drawn from a NACA code.
class GridTest(unittest.TestCase):
    def test_nodes_include_both_edges_and_cluster_symmetrically(self) -> None:
        # The grid starts at 0, ends at 1, is symmetric, always increases, and has much smaller
        # gaps at the ends than in the middle.
        x = CHEBYSHEV
        self.assertEqual(len(x), 200)
        np.testing.assert_array_equal(x[[0, -1]], [0, 1])
        np.testing.assert_allclose(x + x[::-1], 1, atol=1e-7)
        self.assertTrue(np.all(np.diff(x) > 0))
        self.assertLess(x[1], 0.01 * (x[100] - x[99]))
        np.testing.assert_allclose(chebyshev_grid(3), [0, 0.5, 1])

    def test_physical_stations_span_each_profile(self) -> None:
        # Two noses, one at 0 and one slightly in front of it. Each grid must start at its own
        # nose and end at 1.
        noses = np.array([0, -0.005], dtype=np.float32)
        x = physical_stations(CHEBYSHEV, noses)
        np.testing.assert_array_equal(x[:, 0], noses)
        np.testing.assert_array_equal(x[:, -1], [1, 1])
        np.testing.assert_array_equal(x[0], CHEBYSHEV)
        np.testing.assert_array_equal(x[1], physical_stations(CHEBYSHEV, noses[1]))
        self.assertTrue(np.all(np.diff(x, axis=1) > 0))
        for invalid in (np.nan, 1.0, [[0.0]]):
            with self.assertRaises(ValueError):
                physical_stations(CHEBYSHEV, invalid)

    def test_only_the_shared_chebyshev_grid_is_valid(self) -> None:
        # Evenly spaced, reversed and shortened grids must all be refused.
        validate_grid(CHEBYSHEV)
        for grid in (UNIFORM, CHEBYSHEV[::-1], CHEBYSHEV[:-1]):
            with self.assertRaisesRegex(ValueError, "Chebyshev"):
                validate_grid(grid)
        with self.assertRaisesRegex(ValueError, "Chebyshev"):
            generate_naca_sample("2412", UNIFORM, 5, 3e6)

    def test_float32_mapping_rejects_collapsed_or_reversed_nodes(self) -> None:
        # With a nose at 0.9999 the airfoil is so short that neighboring stations get the same
        # float32 number. The other two inputs do not increase from nose to tail.
        for nodes, nose in ((CHEBYSHEV, [0, 0.9999]), (CHEBYSHEV[::-1], 0), ([0, 0, 1], 0)):
            with self.subTest(nose=nose), self.assertRaisesRegex(ValueError, "increasing"):
                physical_stations(nodes, nose)
        for invalid in ([0, np.nan, 1], [0, 1.5], [[0, 1]]):
            with self.subTest(nodes=invalid), self.assertRaises(ValueError):
                physical_stations(invalid, 0)

    def test_naca_codes_reject_inconsistent_camber_or_zero_thickness(self) -> None:
        # These codes contradict themselves, for example a curved airfoil without a position for
        # the curve, or a thickness of 0.
        for code in ("2012", "0412", "09912", "0000", "2400", "23000"):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "NACA"):
                generate_naca_sample(code, CHEBYSHEV, 0, 3e6)

    def test_naca_profiles_share_a_closed_trailing_edge(self) -> None:
        # At the tail both surfaces must meet at height 0. A symmetric airfoil (0012) must have
        # mirrored surfaces.
        for code in ("0012", "2412", "4415", "23012", "23112"):
            with self.subTest(code=code):
                y = generate_naca_geometry(code, CHEBYSHEV)["airfoil_y"]
                self.assertTrue(np.all(y[0] >= y[1]))
                self.assertEqual(y[0, 0], y[1, 0])
                np.testing.assert_array_equal(y[:, -1], [0, 0])
        symmetric = generate_naca_sample("0012", CHEBYSHEV, 0, 3e6)
        self.assertEqual(float(symmetric["x_le"]), 0)
        upper, lower = symmetric["airfoil_y"]
        np.testing.assert_allclose(upper, -lower)

    def test_naca_inputs_match_the_apps_at_the_trailing_edge(self) -> None:
        # The steeper upper surface of 9818 has only two nodes beyond the last face.
        for code, upper, lower in (
            ("2412", (3, 0.000073978736), (3, -0.000027386819)),
            ("9818", (2, 0.000275780563), (3, 0.000191552201)),
        ):
            with self.subTest(code=code):
                outline = generate_naca_geometry(code, CHEBYSHEV)["airfoil_y"]
                sample = generate_naca_sample(code, CHEBYSHEV, 5, 3e6)
                y = sample["airfoil_y"]
                self.assertEqual(y.dtype, np.float32)
                for side, (count, height) in enumerate((upper, lower)):
                    np.testing.assert_array_equal(y[side, :-count], outline[side, :-count])
                    np.testing.assert_allclose(y[side, -count:], height, rtol=0, atol=1e-10)

    def test_naca_cambered_nose_includes_the_return_arc(self) -> None:
        sample = generate_naca_sample("2412", CHEBYSHEV, 5, 3e6)
        np.testing.assert_array_equal(sample["station_grid"], CHEBYSHEV)
        self.assertEqual(sample["x_le"].shape, ())
        self.assertEqual(sample["x_le"].dtype, np.float32)
        self.assertAlmostEqual(float(sample["x_le"]), -0.00007793, places=7)
        upper, lower = sample["airfoil_y"]
        self.assertEqual(upper[0], lower[0])
        # The second station is still upstream of x/c = 0 on both branches.
        self.assertGreater(lower[1], 0)
        self.assertLess(lower[1], lower[0])


# Tests for loading prepared cases and for refusing damaged ones.
class ArchiveTest(unittest.TestCase):
    def test_prepared_cases_reject_a_collapsed_chord(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            splits = {"full_train": ["a"], "full_val": ["b"], "full_test": ["c"]}
            (folder / "manifest.json").write_text(json.dumps(splits), encoding="utf-8")
            np.savez(folder / "a.npz", station_grid=CHEBYSHEV, x_le=0.9999, flow_params=np.zeros(3))
            with self.assertRaisesRegex(ValueError, "x_le"):
                read_cases(folder, "train", fields=("flow_params",))

    def test_invalid_archive_values_cannot_be_silently_cast_or_reordered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = {"full_train": ["a"], "full_val": ["v"], "full_test": ["t"]}
            (root / "manifest.json").write_text(json.dumps(groups), encoding="utf-8")
            sample = generate_naca_sample("2412", CHEBYSHEV, 3, 3e6)
            y = sample["airfoil_y"]
            # Each line has a field, a bad value for it and a part of the expected error message.
            for field, value, message in (
                ("cp", y + 100j, "real numeric"),
                ("cf", y.astype(str), "real numeric"),
                ("coeffs", np.array([1.0, np.inf]), "finite"),
                ("airfoil_y", y[::-1], "surfaces cross"),
                ("flow_params", np.array([4.0, 12.0, 0.3]), "sine/cosine"),
                ("flow_params", np.array([0.0, 1.0, -0.5]), "Reynolds"),
            ):
                arrays: dict[str, Any] = {"station_grid": CHEBYSHEV, "x_le": 0.0, field: value}
                np.savez(root / "a.npz", **arrays)
                with self.subTest(field=field, message=message), self.assertRaisesRegex(ValueError, message):
                    read_cases(root, "train", fields=(field,))

    def test_manifest_rejects_nonportable_case_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            # Windows reserves these names for devices, so files with these names cannot be
            # created there.
            for name in ("aux", "NUL", "con.txt", "Lpt9", "COM1"):
                splits = {"full_train": ["a"], "full_test": [name]}
                path.write_text(json.dumps(splits), encoding="utf-8")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "reserved"):
                    read_manifest(path, prepared=False)

    @unittest.skipUnless(importlib.util.find_spec("pydantic"), "requires the cache extra")
    def test_cache_decodes_json_bytes_and_converts_fields_to_float32(self) -> None:
        from neurafoil.data.cache import read_cached_wall

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.npz"
            # Write a small cache file as an older tool would, and read it back.
            metadata = {
                "case_name": path.stem,
                "time": 1,
                "patch": "aerofoil",
                "p_ref": 0.0,
                "pressure_dimensions": "[0 2 -2 0 0 0 0]",
                "wall_shear_stress_dimensions": "[0 2 -2 0 0 0 0]",
                "coefficients": {"time": 1, "Cl": 0.4, "Cd": 0.01},
            }
            raw = json.dumps(metadata).encode()
            vector = np.ones((4, 3), dtype=np.float64)
            np.savez(
                path,
                metadata=raw,
                face_centers=vector,
                face_area_vectors=vector,
                pressure=vector[:, 0],
                wall_shear_stress=vector,
            )
            wall = read_cached_wall(path)
            for field in (wall.centers, wall.area_vectors, wall.pressure, wall.shear):
                self.assertEqual(field.dtype, np.float32)
            # Then try a wrong number type and a wrong metadata shape.
            np.savez(path, metadata=raw, face_centers=vector + 1j)
            with self.assertRaisesRegex(ValueError, "real numeric"):
                read_cached_wall(path)
            np.savez(path, metadata=[raw])
            with self.assertRaisesRegex(ValueError, "scalar JSON"):
                read_cached_wall(path)
