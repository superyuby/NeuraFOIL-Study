"""Exercise command-line validation before loading models or scoring cases."""

import io
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from neurafoil.cli import compare, plot, predict, preprocess, print_message, study, train
from neurafoil.data.grid import CHEBYSHEV
from neurafoil.data.naca import generate_naca_sample
from neurafoil.paths import REPO_ROOT, checkpoint_path


class CommandTest(unittest.TestCase):
    def assert_cli_error(self, command: Callable[[list[str]], None], args: list[str], message: str) -> None:
        # Helper: run a command, expect it to stop with exit code 2 (the usual code for wrong
        # input), and check that the printed error contains the given text.
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
            command(args)
        self.assertEqual(failure.exception.code, 2)
        self.assertIn(message, errors.getvalue())

    def test_help_from_outside_checkout(self) -> None:
        # Start each command as a separate program from another folder. The ASCII setting imitates
        # an old terminal without special characters.
        with tempfile.TemporaryDirectory() as tmp:
            for command in ("preprocess", "train", "predict", "compare", "plot", "study"):
                with self.subTest(command=command):
                    result = subprocess.run(
                        [sys.executable, "-B", str(REPO_ROOT / f"{command}.py"), "--help"],
                        cwd=tmp,
                        env={**os.environ, "PYTHONIOENCODING": "ascii"},
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    self.assertIn("--help", result.stdout)

    def test_checkpoint_paths_distinguish_variants_and_seeds(self) -> None:
        folder = Path("my study")
        for seed in (42, 43):
            for attention, name in ((False, "cnn"), (True, "self_attention")):
                path = checkpoint_path(folder, attention=attention, seed=seed)
                self.assertEqual(path, folder / f"{name}_{seed}.pt")

    def test_existing_or_conflicting_outputs_fail_before_computation(self) -> None:
        # The fake functions raise an error if they are called. This proves that the output check
        # happens before any real work starts.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(compare, "compare", side_effect=AssertionError("unexpected scoring")),
            patch.object(predict, "checkpoint_path", side_effect=AssertionError("unexpected model lookup")),
        ):
            root = Path(tmp)
            csv, png, npz = (root / f"existing.{ext}" for ext in ("csv", "png", "npz"))
            for path in (csv, png, npz):
                path.write_bytes(b"untouched")
            for flag, path in (("--save", npz), ("--plot", png)):
                self.assert_cli_error(predict.main, [flag, str(path)], "already exists")
            self.assert_cli_error(plot.main, ["sampling", "--out", str(png)], "already exists")
            self.assert_cli_error(compare.main, ["--csv", str(csv)], "already exists")
            for path in (csv, png, npz):
                self.assertEqual(path.read_bytes(), b"untouched")

            other = str(root / "output.other")
            self.assert_cli_error(predict.main, ["--save", other], ".npz")
            self.assert_cli_error(predict.main, ["--plot", other], ".png")
            self.assert_cli_error(compare.main, ["--csv", other], ".csv")
            path = root / "new.npz"
            for image in (path, path / "nested.png"):
                self.assert_cli_error(
                    predict.main, ["--save", str(path), "--plot", str(image)], "separate files"
                )
            self.assertFalse(path.exists())

    def test_dangling_plot_symlink_cannot_replace_the_prediction_archive(self) -> None:
        # A symlink is a file that points to another file. Here, the figure points to the archive,
        # so writing one would overwrite the other.
        with tempfile.TemporaryDirectory() as tmp:
            # Windows can shorten the name of the temporary folder, which would give this file two paths.
            target = Path(tmp).resolve() / "new.npz"
            image = Path(tmp) / "figure.png"
            try:
                image.symlink_to(target)
            except OSError:
                self.skipTest("Creating symlinks requires additional permissions on this platform")
            self.assert_cli_error(
                predict.main, ["--plot", str(image), "--save", str(target)], "separate files"
            )
            self.assert_cli_error(plot.main, ["sampling", "--out", str(image)], "already exists")
            self.assertFalse(target.exists())

    def test_missing_plot_extra_fails_before_prediction(self) -> None:
        # Pretend that Matplotlib is not installed.
        with tempfile.TemporaryDirectory() as tmp, patch.object(plot, "find_spec", return_value=None):
            output = str(Path(tmp) / "figure.png")
            self.assert_cli_error(predict.main, ["--plot", output], "optional 'plot' extra")
            self.assert_cli_error(plot.main, ["sampling", "--out", output], "optional 'plot' extra")
            self.assertFalse(Path(output).exists())

    def test_invalid_profiles_and_bad_inputs_are_cli_errors(self) -> None:
        # A missing file, an invalid code, a file of the wrong type and an array with text in it.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.npz"
            self.assert_cli_error(predict.main, ["--input", str(path)], "input.npz")
            self.assert_cli_error(predict.main, ["--naca", "invalid"], "NACA")
            with path.open("wb") as stream:
                np.save(stream, np.zeros(2))
            self.assert_cli_error(predict.main, ["--input", str(path)], "wrong format")
            np.savez(path, station_grid=np.array(["bad"]))
            self.assert_cli_error(predict.main, ["--input", str(path)], "numeric array")

    def test_prediction_validates_flow_before_checkpoint_lookup(self) -> None:
        # 4 and 12 cannot be the sine and cosine of any angle.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.npz"
            sample = generate_naca_sample("2412", CHEBYSHEV, 5, 3e6)
            np.savez(
                path, station_grid=CHEBYSHEV, x_le=0.0, airfoil_y=sample["airfoil_y"], flow_params=[4, 12, 0]
            )
            self.assert_cli_error(predict.main, ["--input", str(path)], "sine/cosine")

    def test_invalid_seeds_fail_before_any_training_or_model_lookup(self) -> None:
        for main in (study.main, train.main, compare.main):
            with self.subTest(command=main.__module__):
                self.assert_cli_error(main, ["--seeds", "42", str(42 + 2**32)], "4294967295")
        self.assert_cli_error(predict.main, ["--seed", "-1"], "4294967295")

    def test_compare_scores_every_seed_of_a_study_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(compare, "compare") as scoring:
            compare.main(["--weights", tmp])
            self.assertEqual(scoring.call_args.args[2], [42])
            (Path(tmp) / "run.json").write_text('{"seeds": [7, 8]}', encoding="utf-8")
            for args, expected in ([], [7, 8]), (["--seeds", "8"], [8]):
                compare.main(["--weights", tmp, *args])
                self.assertEqual(scoring.call_args.args[2], expected)

    def test_compare_rejects_malformed_seed_defaults_before_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(compare, "compare") as scoring:
            for raw in (
                "{",
                "null",
                '["seeds"]',
                "{}",
                '{"seeds": 42}',
                '{"seeds": []}',
                '{"seeds": [7, 7]}',
                '{"seeds": [true]}',
                '{"seeds": [-1]}',
            ):
                with self.subTest(plan=raw):
                    (Path(tmp) / "run.json").write_text(raw, encoding="utf-8")
                    self.assert_cli_error(compare.main, ["--weights", tmp], "Invalid study plan")
            scoring.assert_not_called()
            compare.main(["--weights", tmp, "--seeds", "8"])
            self.assertEqual(scoring.call_args.args[2], [8])

    def test_compare_does_not_fall_back_to_seed_42_for_a_broken_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(compare, "compare") as scoring:
            try:
                (Path(tmp) / "run.json").symlink_to(Path(tmp) / "missing.json")
            except OSError:
                self.skipTest("Creating symlinks requires additional permissions on this platform")
            self.assert_cli_error(compare.main, ["--weights", tmp], "Invalid study plan")
            scoring.assert_not_called()

    def test_failed_conversion_is_a_cli_error(self) -> None:
        with patch.object(preprocess, "preprocess", side_effect=ValueError("Corrupt case")):
            self.assert_cli_error(preprocess.main, ["--source", "cases"], "Corrupt case")

    def test_crashes_show_the_full_error(self) -> None:
        # These errors come from bugs, a full disk or too little memory, not from wrong input.
        for main, work, args in (
            (study.main, "neurafoil.cli.study.check_data", []),
            (train.main, "neurafoil.training.train", []),
            (compare.main, "neurafoil.cli.compare.compare", []),
            (predict.main, "neurafoil.cli.predict._run", []),
            (preprocess.main, "neurafoil.cli.preprocess.preprocess", ["--source", "cases"]),
            (plot.main, "neurafoil.cli.plot.check_plot_output", ["sampling"]),
        ):
            for error in (KeyError, TypeError, RuntimeError):
                with (
                    self.subTest(work=work, error=error),
                    patch(work, side_effect=error("cp")),
                    self.assertRaises(error),
                ):
                    main(args)

    def test_redirected_console_handles_unicode_filenames(self) -> None:
        # cp1252 is an old Windows character set without the letter α.
        output = io.BytesIO()
        with io.TextIOWrapper(output, encoding="cp1252") as stream, redirect_stdout(stream):
            print_message("Saved α.png")
            stream.flush()
            self.assertEqual(output.getvalue().strip(), b"Saved \\u03b1.png")
