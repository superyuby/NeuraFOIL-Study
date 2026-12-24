"""Verify the study plan, held-out split and recovery safeguards."""

import argparse
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import patch

import numpy as np

from neurafoil.cli.study import check_data, main, prepare_output
from neurafoil.cli.variants import add_variant_arguments, selected_variants
from neurafoil.data.grid import CHEBYSHEV
from neurafoil.data.io import SHAPES, case_checksum, read_case, read_cases, read_manifest
from neurafoil.paths import DEFAULT_DATA
from neurafoil.provenance import (
    check_test_split,
    data_fingerprint,
    matches_data_fingerprint,
    source_fingerprint,
    split_fingerprint,
    validate_distinct_inputs,
    validate_seeds,
)
from tests.fixtures import write_fixture, write_training_cases


class StudyTest(unittest.TestCase):
    def test_prepared_manifest_requires_a_separate_validation_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            manifest = {"full_train": ["a"], "full_test": ["b"]}
            path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(read_manifest(path, prepared=False), manifest)
            with self.assertRaisesRegex(ValueError, "full_val"):
                read_manifest(path, prepared=True)

    def test_check_prints_the_default_plan_without_creating_a_run(self) -> None:
        # Replace the data check with a fake answer, so that this test does not need the real
        # dataset.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "study"
            output = io.StringIO()
            with (
                patch("neurafoil.cli.study.check_data", return_value={"data_sha256": "example"}) as check,
                redirect_stdout(output),
            ):
                main(["--device", "mps", "--out", str(out), "--check"])
            check.assert_called_once_with(DEFAULT_DATA)
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["seeds"], [42, 43, 44])
            self.assertEqual(plan["epochs"], 5500)
            self.assertEqual(plan["device"], "mps")
            self.assertEqual(plan["variants"], ["cnn", "self_attention"])
            self.assertEqual(plan["coefficient_pooling"], "mean")
            self.assertEqual(plan["primary_metrics"], ["cp", "cf"])
            self.assertEqual(plan["loss"], "median_scaled_mae_v1")
            self.assertEqual(plan["loss_weights"], {"cp": 0.4, "cf": 0.4, "coeffs": 0.2})
            self.assertEqual(plan["source_sha256"], source_fingerprint())
            self.assertFalse(out.exists())

    def test_preflight_supports_a_numpy_only_environment(self) -> None:
        # Pretend that PyTorch is not installed. --check must still work, but training must be
        # refused.
        output = io.StringIO()
        with (
            patch("neurafoil.cli.study.check_data", return_value={"data_sha256": "example"}),
            patch("neurafoil.provenance.version", side_effect=PackageNotFoundError("torch")),
            redirect_stdout(output),
        ):
            main(["--check"])
            self.assertEqual(json.loads(output.getvalue())["torch"], "unavailable")
            with (
                tempfile.TemporaryDirectory() as tmp,
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                main(["--out", str(Path(tmp) / "missing-torch")])

    def test_split_identity_includes_case_order_and_target_content(self) -> None:
        # Changing the order of the cases or a single value must change the fingerprint.
        cases = {key: np.zeros((2, *shape), dtype=np.float32) for key, shape in SHAPES.items()}
        cases["station_grid"] = CHEBYSHEV
        cases["x_le"] = np.zeros(2, dtype=np.float32)
        original = split_fingerprint(["a", "b"], cases)
        self.assertNotEqual(split_fingerprint(["b", "a"], cases), original)
        cases["cp"][0, 0, 3] = 0.1
        changed = split_fingerprint(["a", "b"], cases)
        self.assertNotEqual(changed, original)
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "test.csv"
            check_test_split(report, original)
            report.write_text(f"split_sha256\n{original}\n", encoding="utf-8")
            check_test_split(report, original)
            with self.assertRaisesRegex(ValueError, "test cases do not match"):
                check_test_split(report, changed)

    def test_signed_zero_cannot_hide_a_duplicate(self) -> None:
        cases = {"airfoil_y": np.zeros((2, 2, 200)), "x_le": np.zeros(2), "flow_params": np.zeros((2, 3))}
        cases["flow_params"][:, 1] = 1
        cases["flow_params"][1, 0] = -0.0
        with self.assertRaisesRegex(ValueError, "Duplicate geometry and flow"):
            validate_distinct_inputs(train=cases)
        self.assertTrue(np.signbit(cases["flow_params"][1, 0]))

    def test_resume_preflight_requires_matching_run_without_creating_files(self) -> None:
        # You cannot resume a study that was never started.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("neurafoil.cli.study.check_data", return_value={"data_sha256": "example"}),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            folder = Path(tmp) / "missing"
            with self.assertRaises(SystemExit):
                main(["--resume", "--check", "--out", str(folder)])
            self.assertFalse(folder.exists())

    def test_select_one_or_both_encoders(self) -> None:
        # Try every option and look at the variants in the printed plan.
        for option, variants in (
            ("--no-self-attention", ["cnn"]),
            ("--self-attention", ["self_attention"]),
            ("--no-attention", ["cnn"]),
            ("--attention", ["self_attention"]),
            ("--both", ["cnn", "self_attention"]),
        ):
            with (
                self.subTest(option=option),
                patch("neurafoil.cli.study.check_data", return_value={"data_sha256": "example"}),
            ):
                output = io.StringIO()
                with redirect_stdout(output):
                    main([option, "--check"])
                self.assertEqual(json.loads(output.getvalue())["variants"], variants)

    def test_individual_commands_default_to_cnn_and_reject_contradictory_flags(self) -> None:
        # "paired" is True for study.py and False for train.py and predict.py.
        for paired in (False, True):
            parser = argparse.ArgumentParser()
            add_variant_arguments(parser, paired=paired)
            default = (False, True) if paired else (False,)
            self.assertEqual(selected_variants(parser.parse_args([])), default)
            for args in (
                ["--both", "--self-attention"],
                ["--both", "--no-self-attention"],
                ["--no-self-attention", "--self-attention"],
                ["--attention", "--no-attention"],
            ):
                with (
                    self.subTest(paired=paired, args=args),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parser.parse_args(args)

    def test_code_identity_is_portable_and_covers_local_edits(self) -> None:
        # Windows ends lines with \r\n and other systems with \n. That must not matter, but a real
        # change in the code must.
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            module = package / "data" / "features.py"
            module.parent.mkdir()
            module.write_bytes(b"x = 1\n")
            first = source_fingerprint(package)
            module.write_bytes(b"x = 1\r\n")
            self.assertEqual(first, source_fingerprint(package))
            module.write_bytes(b"x = 2\n")
            self.assertNotEqual(first, source_fingerprint(package))

    def test_only_scoring_accepts_the_old_fingerprint_with_checksums(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            manifest = write_training_cases(data)
            write_fixture(data, "held_out", 8)
            train, val = read_cases(data, "train"), read_cases(data, "val")
            original = data_fingerprint(data, train, val)
            checksums = {
                name: case_checksum(read_case(data / f"{name}.npz"))
                for names in manifest.values()
                for name in names
            }
            # Older checkpoints hashed the checksums between the case lists and the arrays.
            legacy = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
            legacy.update(json.dumps(checksums, sort_keys=True).encode())
            for split in (train, val):
                for key in (*SHAPES, "station_grid", "x_le"):
                    legacy.update(split[key].astype("<f4").tobytes())
            self.assertFalse(matches_data_fingerprint(legacy.hexdigest(), data, train, val))

            text = json.dumps({**manifest, "case_sha256": checksums})
            (data / "manifest.json").write_text(text, encoding="utf-8")
            self.assertEqual(data_fingerprint(data, train, val), original)
            self.assertTrue(matches_data_fingerprint(original, data, train, val))
            self.assertTrue(matches_data_fingerprint(legacy.hexdigest(), data, train, val))
            val["cp"][0, 0, 0] += 1
            self.assertFalse(matches_data_fingerprint(legacy.hexdigest(), data, train, val))

    def test_preflight_checks_held_out_files_without_loading_them(self) -> None:
        # First the test file is missing, then it is empty, then it has no arrays of a case. Changing a
        # validation case must change the data fingerprint but not the scales, which come from the
        # training cases only.
        counts = {"full_train": 2, "full_val": 1, "full_test": 1}
        with tempfile.TemporaryDirectory() as tmp, patch("neurafoil.cli.study.EXPECTED_COUNTS", counts):
            data = Path(tmp)
            write_training_cases(data)
            with self.assertRaisesRegex(FileNotFoundError, "held_out"):
                check_data(data)
            (data / "held_out.npz").touch()
            with self.assertRaisesRegex(ValueError, "held_out.npz is damaged"):
                check_data(data)
            np.savez(data / "held_out.npz", placeholder=0)
            with self.assertRaisesRegex(ValueError, "held_out.npz is missing airfoil_y"):
                check_data(data)
            # The right names suffice. These scalar placeholders would fail shape validation.
            placeholders = dict.fromkeys((*SHAPES, "station_grid", "x_le"), False)
            np.savez(data / "held_out.npz", **placeholders)
            first = check_data(data)
            write_fixture(data, "v", 8)
            second = check_data(data)
            self.assertEqual(first["target_scales"], second["target_scales"])
            self.assertEqual(first["split_ids_sha256"], second["split_ids_sha256"])
            self.assertNotEqual(first["data_sha256"], second["data_sha256"])
            (data / "v.npz").write_bytes((data / "a.npz").read_bytes())
            with self.assertRaisesRegex(ValueError, "Duplicate geometry and flow"):
                check_data(data)

    def test_seeds_are_distinct_unsigned_32_bit_integers(self) -> None:
        # The first line has valid seeds. The loop has an empty list, doubles, seeds that are too
        # large, a negative one and a True.
        validate_seeds([0, 42, 2**32 - 1])
        for seeds in ([], [42, 42], [42, 42 + 2**32], [2**64], [-1], [True]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                validate_seeds(seeds)

    def test_resume_requires_matching_run_metadata(self) -> None:
        # Resume works with the same settings and fails as soon as one of them is different.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "study"
            settings = {
                "data_sha256": "original",
                "source_sha256": "source",
                "seeds": [42],
                "device": "cpu",
                "variants": ["cnn", "self_attention"],
            }
            prepare_output(folder, settings, resume=False)
            with self.assertRaises(FileExistsError):
                prepare_output(folder, settings, resume=False)
            for key, value in [
                ("data_sha256", "changed"),
                ("source_sha256", "changed"),
                ("variants", ["cnn"]),
            ]:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "same dataset"):
                    prepare_output(folder, {**settings, key: value}, resume=True)
            prepare_output(folder, settings, resume=True)
            self.assertEqual(json.loads((folder / "run.json").read_bytes()), settings)
