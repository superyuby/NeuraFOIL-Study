"""Exercise the raw OpenFOAM reader on a small, self-contained extruded wall."""

import gzip
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neurafoil.data.forces import reconstruct_forces
from neurafoil.data.grid import CHEBYSHEV, UNIFORM
from neurafoil.data.io import read_cases, read_manifest
from neurafoil.data.openfoam import read_openfoam
from neurafoil.data.preprocessing import preprocess, split_cases
from neurafoil.paths import DEFAULT_DATA


def write_case(case: Path) -> None:
    """Create four oriented wall faces and one unrelated face before the patch.

    This writes a tiny OpenFOAM case by hand: two faces on the upper surface (y = 0.1) and two on
    the lower one (y = -0.1). Some files are compressed and some are not, because the reader must
    handle both.
    """
    mesh = case / "constant/polyMesh"
    solution = case / "20000"
    forces = case / "postProcessing/forceCoeffs1/0"
    for folder in (mesh, solution, forces):
        folder.mkdir(parents=True)
    # "startFace 1" means that the airfoil begins at the second face in the list.
    (mesh / "boundary").write_text("aerofoil { type wall; nFaces 4; startFace 1; }", encoding="ascii")
    # Which cell each face belongs to. The order is mixed on purpose, so that a mistake in the
    # lookup would give wrong pressures.
    (mesh / "owner").write_text("5\n(\n0\n2\n0\n3\n1\n)\n", encoding="ascii")
    points: list[str] = []
    faces = ["4(0 1 2 3)"]
    for x, y in [(0, 0.1), (1, 0.1), (0, -0.1), (1, -0.1)]:
        start = len(points)
        indices = list(range(start, start + 4))
        # Reverse the corner order for the lower surface, so that its area arrow points the other
        # way.
        if y < 0:
            indices.reverse()
        faces.append("4(" + " ".join(map(str, indices)) + ")")
        # Four corners per face: a small strip that is 0.2 long and 1 wide.
        for offset, z in [(-0.1, 0), (0.1, 0), (0.1, 1), (-0.1, 1)]:
            points.append(f"({x + offset} {y} {z})")
    for field, lines in [("points", points), ("faces", faces)]:
        with gzip.open(mesh / f"{field}.gz", "wt", encoding="ascii", newline="\r\n") as stream:
            stream.write(f"{len(lines)}\n(\n" + "\n".join(lines) + "\n)\n")
    dimensions = "dimensions [0 2 -2 0 0 0 0];\n"
    (solution / "p").write_text(
        dimensions
        + "internalField nonuniform List<scalar>\n4\n(\n4\n6\n2\n8\n)\n;"
        + "\nboundaryField { aerofoil { type zeroGradient; } }",
        encoding="ascii",
    )
    with gzip.open(solution / "wallShearStress.gz", "wt", encoding="ascii", newline="\r\n") as stream:
        stream.write(
            dimensions + "aerofoil { value nonuniform List<vector>\n4\n(\n" + "(-1 0 0)\n" * 4 + "    )\n; }"
        )
    # The first row is from an early time step and must be ignored.
    (forces / "coefficient.dat").write_text("# Time Cd Cs Cl\n1 0 0 0\n20000 0.01 0 0.4\n", encoding="ascii")


class RawPipelineTest(unittest.TestCase):
    @unittest.skipUnless((DEFAULT_DATA / "manifest.json").is_file(), "needs the prepared AirfRANS data")
    def test_force_reconstruction_on_airfrans_training_cases(self) -> None:
        # This test uses the real dataset and is skipped if you do not have it. The drag we
        # compute from the 200 stations must be very close to the drag from OpenFOAM.
        cases = read_cases(DEFAULT_DATA, "train")
        pressure_lift, drag = reconstruct_forces(cases)
        cl, cd = cases["coeffs"].T
        self.assertEqual(len(cd), 720)
        self.assertTrue(np.all(cd > 0))
        relative_drag_error = np.abs(drag / cd - 1)
        self.assertLess(float(np.median(relative_drag_error)), 0.001)
        self.assertLess(float(np.percentile(relative_drag_error, 90)), 0.003)
        self.assertLess(float(relative_drag_error.max()), 0.01)
        # Drag-direction wall shear alone cannot recover the viscous part of lift.
        self.assertLess(float(np.sqrt(np.mean((pressure_lift - cl) ** 2))), 0.0003)

    def test_rejects_cropped_or_invalid_chebyshev_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Try a missing nose position, NaN, a value that is too large, and two values instead
            # of one.
            root = Path(tmp)
            manifest = {"full_train": ["a"], "full_val": ["v"], "full_test": ["t"]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for value in (None, float("nan"), 1.0, [0.0, 0.1]):
                if value is None:
                    np.savez(root / "a.npz", station_grid=CHEBYSHEV, flow_params=np.zeros(3))
                else:
                    np.savez(root / "a.npz", station_grid=CHEBYSHEV, flow_params=np.zeros(3), x_le=value)
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "x_le"):
                    read_cases(root, "train", fields=("flow_params",))

    def test_native_files_to_split_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Run the complete conversion on three small cases, then load the result and check the
            # numbers. The output folder has a space and a Greek letter in its name on purpose.
            root = Path(tmp)
            names = [f"airFoil2D_SST_2_0_{i}" for i in range(3)]
            manifest = {"full_train": names[:2], "full_test": names[2:]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for name in names:
                write_case(root / name)
            output = root / "CFD results" / "test profiles α"
            counts = preprocess(root, output)
            self.assertEqual(counts, {"full_train": 1, "full_val": 1, "full_test": 1})
            self.assertEqual(json.loads((output / "manifest.json").read_bytes())["full_test"], names[2:])
            for split in ("train", "val", "test"):
                case = read_cases(output, split)
                np.testing.assert_array_equal(case["station_grid"], CHEBYSHEV)
                np.testing.assert_allclose(case["cp"][0, 0], 1 + CHEBYSHEV)
                np.testing.assert_allclose(case["cp"][0, 1], 4 - CHEBYSHEV)
                np.testing.assert_allclose(case["cf"], 0.5)
                np.testing.assert_allclose(case["coeffs"], [[0.4, 0.01]])
            with self.assertRaises(FileExistsError):
                preprocess(root, output)

    def test_new_manifest_detects_a_replaced_case_on_its_first_full_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [f"airFoil2D_SST_{speed}_0_1" for speed in (2, 3, 4)]
            source = root / "manifest.json"
            source.write_text(json.dumps({"full_train": names[:2], "full_test": names[2:]}), encoding="utf-8")
            for name in names:
                write_case(root / name)
            output = root / "prepared"
            preprocess(root, output)
            path = output / "manifest.json"
            manifest = json.loads(path.read_bytes())
            metadata = manifest["preprocessing"]
            self.assertEqual(
                metadata["source_manifest_sha256"], hashlib.sha256(source.read_bytes()).hexdigest()
            )
            self.assertEqual(set(manifest["case_sha256"]), set(names))
            # Replace the test case with a copy of a training case, but keep its name.
            (output / f"{names[2]}.npz").write_bytes((output / f"{names[0]}.npz").read_bytes())
            read_cases(output, "train")
            read_cases(output, "test", fields=("flow_params",))
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                read_cases(output, "test")
            # A manifest that lacks a checksum for one of its cases must be refused as well.
            del manifest["case_sha256"][names[2]]
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "one SHA-256"):
                read_manifest(path, prepared=True)

    def test_manifest_rejects_nonportable_paths_and_case_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            # "TRAIN" and "train" are the same file on many computers. The others are not plain
            # names.
            for name in ("TRAIN", "../case", r"..\case", "C:case", ""):
                manifest = {"full_train": ["train"], "full_test": [name]}
                path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    read_manifest(path, prepared=False)

    def test_validation_is_independent_of_manifest_order_and_preserves_test_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            names = [f"airFoil2D_SST_2_0_{i}" for i in range(22)]
            train, test = names[:20], names[20:]
            path.write_text(json.dumps({"full_train": train, "full_test": test}), encoding="utf-8")
            # Split the cases, reverse the list, and split again. The result must be the same.
            first = split_cases(path)
            train.reverse()
            path.write_text(json.dumps({"full_train": train, "full_test": test}), encoding="utf-8")
            self.assertEqual(split_cases(path), first)
            self.assertEqual(first["full_test"], test)
            self.assertEqual(len(first["full_val"]), 2)
            self.assertCountEqual(first["full_train"] + first["full_val"], train)

    def test_only_internal_pressure_can_supply_zero_gradient_wall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            write_case(case)
            pressure = case / "20000/p"
            # The outlet is long enough to masquerade as the four owner-cell values.
            template = (
                "dimensions [0 2 -2 0 0 0 0];\n"
                "/* internalField uniform -100; */\n"
                "{}\n"
                "boundaryField {{ aerofoil {{ type zeroGradient; }}\n"
                "outlet {{ value nonuniform List<scalar>\n4\n(\n4\n6\n2\n8\n)\n; }} }}"
            )
            pressure.write_text(template.format("internalField uniform 8;"), encoding="ascii")
            np.testing.assert_array_equal(read_openfoam(case).pressure, [8, 8, 8, 8])
            pressure.write_text(
                template.format("internalField nonuniform List<scalar>\n4\n(\n8 12 4 16\n    );"),
                encoding="ascii",
            )
            np.testing.assert_array_equal(read_openfoam(case).pressure, [4, 8, 16, 12])
            for declaration in ("", "internalField nonuniform List<vector> 1((0 0 0));"):
                pressure.write_text(template.format(declaration), encoding="ascii")
                with (
                    self.subTest(declaration=declaration),
                    self.assertRaisesRegex(ValueError, "internalField"),
                ):
                    read_openfoam(case)

    def test_shear_uses_only_the_named_wall_value(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            write_case(case)
            shear = case / "20000/wallShearStress"
            prefix = (
                "dimensions [0 2 -2 0 0 0 0];\n"
                "boundaryField { other-aerofoil { value uniform (99 0 0); }\n"
                "aerofoil { type calculated; /* value uniform (42 0 0); */\n"
                "aux nonuniform List<vector>\n4\n(\n" + "(100 0 0)\n" * 4 + ");\n"
            )
            shear.write_text(prefix + "value uniform (-1 2e-2 0); } }", encoding="ascii")
            np.testing.assert_allclose(read_openfoam(case).shear, [[-1, 0.02, 0]] * 4)
            shear.write_text(
                prefix + "value nonuniform List<vector> 4((1 0 0)(2 0 0)(3 0 0)(4 0 0)); } }",
                encoding="ascii",
            )
            np.testing.assert_array_equal(read_openfoam(case).shear[:, 0], [1, 2, 3, 4])

    def test_shear_rejects_missing_ambiguous_or_malformed_values(self) -> None:
        # Each entry is broken in one way, for example no value, two values, a missing ";", NaN,
        # the wrong type, too few rows, or rows with the wrong number of values.
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            write_case(case)
            shear = case / "20000/wallShearStress"
            prefix = "dimensions [0 2 -2 0 0 0 0];\naerofoil { "
            uniform = "value uniform (1 0 0);"
            for entry in (
                "aux nonuniform List<vector>\n4\n(\n" + "(100 0 0)\n" * 4 + ");",
                uniform + uniform,
                uniform + " } aerofoil { " + uniform,
                uniform.rstrip(";"),
                "value uniform (nan 0 0);",
                "value nonuniform List<scalar> 4(1 2 3 4);",
                "value nonuniform List<vector> 1((1 0 0));",
                "value nonuniform List<vector> 4((1 0 0)(2 0 0)(3 0 0));",
                "value nonuniform List<vector> 4((1 0)(2 0 0 0)(3 0 0)(4 0 0));",
                "value nonuniform List<vector> 4((1 0 0)(2 0 0)(3 0 0)(4 0 0);",
            ):
                shear.write_text(prefix + entry + " }", encoding="ascii")
                with self.subTest(entry=entry), self.assertRaises(ValueError):
                    read_openfoam(case)

    def test_comments_cannot_override_mesh_or_pressure_declarations(self) -> None:
        # Add comments that look like real settings. The reader must ignore them.
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            write_case(case)
            boundary = case / "constant/polyMesh/boundary"
            boundary.write_bytes(b"// aerofoil { startFace 0; nFaces 1; }\n" + boundary.read_bytes())
            faces = case / "constant/polyMesh/faces.gz"
            body = gzip.decompress(faces.read_bytes()).replace(b"4(4 ", b"// wall starts here\n4(4 ")
            faces.write_bytes(gzip.compress(body))
            wall = read_openfoam(case)
            np.testing.assert_array_equal(wall.pressure, [2, 4, 8, 6])
            np.testing.assert_array_equal(wall.centers[:, 0], [0, 1, 0, 1])
            path = case / "20000/p"
            source = path.read_text(encoding="ascii")
            for entry, replacement, error in (
                ("type zeroGradient;", "/* type zeroGradient; */ type fixedValue;", "zeroGradient"),
                (
                    "dimensions [0 2 -2 0 0 0 0];",
                    "// dimensions [0 2 -2 0 0 0 0];\ndimensions [1 -1 -2 0 0 0 0];",
                    "kinematic",
                ),
            ):
                path.write_text(source.replace(entry, replacement), encoding="ascii")
                with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, error):
                    read_openfoam(case)

    def test_force_coefficients_use_named_columns_and_require_a_matching_row(self) -> None:
        # Put the columns in another order. Lift and drag must still be found by their names.
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            write_case(case)
            forces = case / "postProcessing/forceCoeffs1/0/coefficient.dat"
            forces.write_text("# reference speed 2\n# Time Cl Cs Cd\n20000 0.4 0 0.01\n", encoding="ascii")
            wall = read_openfoam(case)
            self.assertEqual((wall.cl, wall.cd), (0.4, 0.01))
            for header in ("", "# Time Cl Cs Cm", "# Time Cd Cd Cl", "# Time Cd Cl"):
                forces.write_text(f"{header}\n20000 0.4 0 0.01\n", encoding="ascii")
                with self.subTest(header=header), self.assertRaisesRegex(ValueError, "header"):
                    read_openfoam(case)

    def test_raw_force_time_must_match_last_solution(self) -> None:
        # The forces are from time 10000 but the fields are from time 20000.
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            write_case(case)
            forces = case / "postProcessing/forceCoeffs1/0/coefficient.dat"
            forces.write_text("# Time Cd Cs Cl\n10000 0.01 0 0.4\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "match time 20000"):
                read_openfoam(case)

    @unittest.skipUnless(importlib.util.find_spec("pydantic"), "requires the cache extra")
    def test_cached_faces_match_raw_cases_and_reject_invalid_metadata(self) -> None:
        # Convert the same cases with both readers. The results must be exactly the same.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [f"airFoil2D_SST_2_0_{i}" for i in range(3)]
            manifest = {"full_train": names[:2], "full_test": names[2:]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for name in names:
                write_case(root / name)
                wall = read_openfoam(root / name)
                metadata = {
                    "case_name": name,
                    "time": "20000",
                    "patch": "aerofoil",
                    "p_ref": 0.0,
                    "pressure_dimensions": "[0 2 -2 0 0 0 0]",
                    "wall_shear_stress_dimensions": "[0 2 -2 0 0 0 0]",
                    "coefficients": {"time": 20000, "Cl": wall.cl, "Cd": wall.cd},
                }
                np.savez(
                    root / f"{name}.npz",
                    face_centers=wall.centers,
                    face_area_vectors=wall.area_vectors,
                    pressure=wall.pressure,
                    wall_shear_stress=wall.shear,
                    metadata=json.dumps(metadata),
                )
            preprocess(root, root / "raw")
            preprocess(root, root / "cached", surface_cache=root)
            for split in ("train", "val", "test"):
                actual = read_cases(root / "cached", split)
                for field, expected in read_cases(root / "raw", split).items():
                    np.testing.assert_array_equal(actual[field], expected)
            for bad, reason in [
                ({"time": "10000"}, "force time mismatch"),
                ({"patch": "inlet"}, "patch"),
                ({"pressure_dimensions": "Pa"}, "pressure_dimensions"),
            ]:
                np.savez(root / f"{names[-1]}.npz", metadata=json.dumps({**metadata, **bad}))
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, reason):
                    preprocess(root, root / "invalid", surface_cache=root)

    def test_failed_case_does_not_publish_a_partial_dataset(self) -> None:
        # The third case is in the manifest, but its files are missing. Then one of them is cut off or has
        # invalid compressed data.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [f"airFoil2D_SST_2_0_{i}" for i in range(3)]
            (root / "manifest.json").write_text(
                json.dumps({"full_train": names[:2], "full_test": names[2:]}), encoding="utf-8"
            )
            for name in names[:2]:
                write_case(root / name)
            with self.assertRaisesRegex(ValueError, names[-1]):
                preprocess(root, root / "prepared")
            write_case(root / names[-1])
            points = root / names[-1] / "constant/polyMesh/points.gz"
            for damaged in (points.read_bytes()[:-20], b"\x1f\x8b\x08" + bytes(7) + b"\xff"):
                points.write_bytes(damaged)
                with self.assertRaisesRegex(ValueError, names[-1]):
                    preprocess(root, root / "prepared")
            self.assertFalse((root / "prepared").exists())

    def test_rejects_mixed_grids(self) -> None:
        # One case uses the Chebyshev grid and the other one evenly spaced stations.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {"full_train": ["a", "b"], "full_val": ["v"], "full_test": ["t"]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            y = np.zeros((2, 200))
            for name, grid in [("a", CHEBYSHEV), ("b", UNIFORM)]:
                np.savez(
                    root / f"{name}.npz",
                    station_grid=grid,
                    x_le=0.0,
                    airfoil_y=y,
                    flow_params=np.array([0.0, 1.0, 0.0]),
                    cp=y,
                    cf=y,
                    coeffs=np.zeros(2),
                )
            with self.assertRaisesRegex(ValueError, "Chebyshev grid"):
                read_cases(root, "train")
