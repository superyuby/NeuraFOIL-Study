"""Numerical checks for sampling and signed wall forces."""

import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from neurafoil.data.grid import CHEBYSHEV, UNIFORM, chebyshev_grid, physical_stations, validate_grid
from neurafoil.data.io import read_case, read_cases, read_manifest
from neurafoil.data.naca import generate_naca_geometry, generate_naca_sample, model_ordinates
from neurafoil.data.openfoam import WallFields
from neurafoil.data.preprocessing import prepare_case
from tests.fixtures import write_fixture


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

    def test_rounding_the_last_height_does_not_convert_a_prepared_tail_again(self) -> None:
        sample = generate_naca_sample("2412", CHEBYSHEV, 5, 3e6)
        x = physical_stations(CHEBYSHEV, sample["x_le"])
        y = sample["airfoil_y"]
        y[0, -1] = np.nextafter(y[0, -1], np.float32(np.inf))
        np.testing.assert_array_equal(model_ordinates(x, y.copy()), y)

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


# Tests for the step from simulation points to our 200 stations.
class SamplingTest(unittest.TestCase):
    def setUp(self) -> None:
        # A tiny fake simulation with only four wall faces, two per surface.
        #
        # Deliberately interleave the surfaces and reverse their point orders.
        centers = np.array([[1, 0, 0], [0, -0.1, 0], [0, 0.1, 0], [1, 0, 0]], dtype=np.float32)
        areas = np.array([[0, -1, 0], [0, 1, 0], [0, -1, 0], [0, 1, 0]], dtype=np.float32)
        pressure = np.array([4, 8, 2, 6], dtype=np.float32)
        shear = np.array([[0, 2, 0], [0, -2, 0], [0, 2, 0], [0, -2, 0]], dtype=np.float32)
        self.wall = WallFields(centers, areas, pressure, shear, 0.4, 0.012)

    def test_linear_fields_and_signed_friction(self) -> None:
        # With two points per surface, the values in between must lie on a straight line.
        #
        # U = 2 gives q = 2. At 30 degrees, the y component contributes one half.
        result = prepare_case("airFoil2D_SST_2_30_fixture", self.wall)
        np.testing.assert_allclose(result["cp"][0], 1 + CHEBYSHEV)
        np.testing.assert_allclose(result["cp"][1], 4 - CHEBYSHEV)
        np.testing.assert_allclose(result["cf"][0], -0.5)
        np.testing.assert_allclose(result["cf"][1], 0.5)
        np.testing.assert_allclose(result["coeffs"], [0.4, 0.012])
        self.assertTrue(all(x.dtype == np.float32 for x in result.values()))

    def test_rejects_missing_branch_or_nonfinite_pressure(self) -> None:
        # The first input has no lower surface, because all area arrows point the same way. The
        # second one has pressure values that are not numbers.
        for bad in (
            replace(self.wall, area_vectors=abs(self.wall.area_vectors)),
            replace(self.wall, pressure=np.full(4, np.nan, dtype=np.float32)),
        ):
            with self.assertRaises(ValueError):
                prepare_case("airFoil2D_SST_2_0_fixture", bad)

    def test_both_surfaces_must_cover_the_actual_nose_and_unit_trailing_edge(self) -> None:
        # Input order is upper tail, lower nose, upper nose, lower tail.
        for x in ([1, 0, -0.005, 1], [2, 0, 0, 2], [1, 0, 0, 0.99], [1, 0.1, 0.1, 1]):
            centers = self.wall.centers.copy()
            centers[:, 0] = x
            with self.subTest(x=x), self.assertRaisesRegex(ValueError, "edge"):
                prepare_case("airFoil2D_SST_2_0_fixture", replace(self.wall, centers=centers))

    def test_rejects_unclassified_faces_before_computing_the_nose(self) -> None:
        # A face with no area or a vertical face could belong to either surface.
        for area, reason in (([0, 0, 0], "zero-area"), ([1, 0, 0], "vertical")):
            wall = replace(
                self.wall,
                centers=np.vstack([self.wall.centers, [-0.1, 0, 0]]),
                area_vectors=np.vstack([self.wall.area_vectors, area]),
                pressure=np.append(self.wall.pressure, 1),
                shear=np.vstack([self.wall.shear, [0, 0, 0]]),
            )
            with self.subTest(area=area), self.assertRaisesRegex(ValueError, reason):
                prepare_case("airFoil2D_SST_2_0_fixture", wall)

    def test_cambered_nose_preserves_the_upstream_suction_peak(self) -> None:
        # Move the nose to x = -0.005 and give it a strong suction. The first station must keep
        # that value.
        centers = self.wall.centers.copy()
        centers[1:3, 0] = -0.005
        centers[[0, 3], 1] = [0.12, -0.12]
        # Tiny differences between the nearest face centres can reverse their order.
        centers[1:3, 1] = [0.00201, 0.002]
        pressure = self.wall.pressure.copy()
        pressure[2] = -20
        wall = replace(self.wall, centers=centers, pressure=pressure)
        case = prepare_case("airFoil2D_SST_2_0_fixture", wall)
        self.assertAlmostEqual(float(case["x_le"]), -0.005)
        self.assertEqual(float(case["cp"][0, 0]), -10)
        self.assertEqual(case["airfoil_y"][0, 0], case["airfoil_y"][1, 0])
        self.assertTrue(np.all(case["airfoil_y"][0] >= case["airfoil_y"][1]))


# Tests for loading prepared cases and for refusing damaged ones.
class ArchiveTest(unittest.TestCase):
    def test_damaged_files_are_named(self) -> None:
        # An empty file, a text file, half of an archive and an archive with one changed byte.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.npz"
            write_fixture(path.parent, "a", 4)
            content = path.read_bytes()
            half = len(content) // 2
            changed = content[:half] + bytes([content[half] ^ 1]) + content[half + 1 :]
            for damaged in (b"", b"text", content[:half], changed):
                path.write_bytes(damaged)
                with self.subTest(size=len(damaged)), self.assertRaisesRegex(ValueError, "a.npz is damaged"):
                    read_case(path)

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
