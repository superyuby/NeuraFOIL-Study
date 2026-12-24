"""Verify inference from a matched pair trained on synthetic Chebyshev cases."""

import io
import re
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from neurafoil import evaluation, inference, training
from neurafoil.cli import predict
from neurafoil.data.grid import CHEBYSHEV
from neurafoil.data.io import read_cases
from neurafoil.data.naca import generate_naca_geometry, generate_naca_sample
from tests.fixtures import write_fixture, write_training_cases


class PredictionTest(unittest.TestCase):
    folder: Path
    case: Path

    @classmethod
    def setUpClass(cls) -> None:
        # This runs once for the whole class, because training is the slow part. All tests below
        # use the same two models, each trained for one epoch. Their predictions are bad, but that
        # does not matter for checking the software.
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        manifest = write_training_cases(cls.folder)
        cls.case = cls.folder / f"{manifest['full_val'][0]}.npz"
        training.train(
            data=cls.folder,
            output=cls.folder,
            seeds=[42],
            variants=(False, True),
            epochs=1,
            batch=2,
            device="cpu",
        )

    def test_cli_matches_model_predictions(self) -> None:
        # Predict in two ways, from Python and from the command line. Both must give the same
        # numbers.
        sample = read_cases(self.folder, "val")
        for flag, name in [("--no-self-attention", "cnn"), ("--self-attention", "self_attention")]:
            with self.subTest(variant=name):
                model, stats = inference.load_model(self.folder, attention=name == "self_attention")
                outputs = inference.predict(
                    model,
                    stats,
                    sample["airfoil_y"],
                    sample["flow_params"],
                    x_le=sample["x_le"],
                    return_weights=True,
                )
                self.assertEqual(outputs["cp"].shape, (1, 2, 200))
                self.assertEqual(outputs["cf"].shape, (1, 2, 200))
                self.assertEqual(outputs["coeffs"].shape, (1, 2))
                if name == "self_attention":
                    weights = outputs["weights"]
                    self.assertEqual(weights.shape, (1, 4, 200, 200))
                    self.assertTrue((weights >= 0).all())
                    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 4, 200))
                else:
                    self.assertNotIn("weights", outputs)

                path = self.folder / f"{name}.npz"
                predict.main(
                    [flag, "--weights", str(self.folder), "--input", str(self.case), "--save", str(path)]
                )
                with np.load(path, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["station_grid"], CHEBYSHEV)
                    np.testing.assert_array_equal(saved["x_le"], sample["x_le"][0])
                    self.assertNotIn("cnn_weights", saved)
                    self.assertEqual("self_attention_weights" in saved, name == "self_attention")
                    for key, tensor in outputs.items():
                        self.assertTrue(torch.isfinite(tensor).all())
                        np.testing.assert_allclose(saved[f"{name}_{key}"], tensor[0].numpy())

    def test_saved_naca_prediction_replays_without_extending_the_edge_twice(self) -> None:
        # Save a prediction, use that file as the input of a second one, and compare the two.
        first, replay = self.folder / "naca.npz", self.folder / "replay.npz"
        options = ["--both", "--weights", str(self.folder)]
        predict.main([*options, "--naca", "2412", "--save", str(first)])
        predict.main([*options, "--input", str(first), "--save", str(replay)])
        with np.load(first, allow_pickle=False) as original, np.load(replay, allow_pickle=False) as saved:
            expected = generate_naca_sample("2412", CHEBYSHEV, 5, 3e6)
            np.testing.assert_array_equal(original["airfoil_y"], expected["airfoil_y"])
            np.testing.assert_array_equal(saved["airfoil_y"], original["airfoil_y"])
            for name in ("cnn", "self_attention"):
                for field in ("cp", "cf", "coeffs"):
                    key = f"{name}_{field}"
                    np.testing.assert_allclose(saved[key], original[key])

    def test_closed_tail_from_a_file_gives_the_same_input_as_the_naca_code(self) -> None:
        expected = generate_naca_sample("2412", CHEBYSHEV, 5, 3e6)
        arrays: dict[str, Any] = {**expected, **generate_naca_geometry("2412", CHEBYSHEV)}
        closed, output = self.folder / "closed.npz", self.folder / "converted.npz"
        np.savez(closed, **arrays)
        predict.main(["--weights", str(self.folder), "--input", str(closed), "--save", str(output)])
        with np.load(output) as saved:
            np.testing.assert_array_equal(saved["airfoil_y"], expected["airfoil_y"])

    def test_cases_outside_the_training_range_give_a_warning(self) -> None:
        # The limits themselves are fine. A saved case must also give the warning when it is reused.
        saved = str(self.folder / "steep.npz")
        for options, expected in (
            (["--aoa", "-5", "--re", "2e6"], False),
            (["--aoa", "15", "--re", "6e6"], False),
            (["--aoa", "-5.1"], True),
            (["--aoa", "15.1", "--save", saved], True),
            (["--input", saved], True),
            (["--re", "1.9e6"], True),
            (["--re", "6.1e6"], True),
        ):
            with self.subTest(options=options), redirect_stderr(io.StringIO()) as errors:
                predict.main(["--weights", str(self.folder), *options])
                self.assertEqual("outside the training range" in errors.getvalue(), expected)

    def test_unusual_shapes_give_a_warning(self) -> None:
        with np.load(self.case) as case:
            sample = dict(case)
        height = sample["airfoil_y"]
        opening = np.linspace(0, 0.00126, height.shape[1])
        files: dict[str, dict[str, Any]] = {
            "percent": {"airfoil_y": 100 * height},
            "lowered": {"airfoil_y": height - 0.001},
            "open_tail": {"airfoil_y": height + [opening, -opening]},
            "closed_tail": {"airfoil_y": np.where(np.arange(height.shape[1]) < 194, height, 0)},
            "nose": {"x_le": np.float32(0.5)},
        }
        usual = [["--naca", code] for code in ("0005", "00020", "1205", "7720", "13005", "45020")]
        usual.append(["--input", str(self.case)])
        codes = ("0004", "0021", "8412", "2112", "2812", "22012", "53012", "23112")
        unusual = [["--naca", code] for code in codes]
        with tempfile.TemporaryDirectory() as tmp:
            for name, changes in files.items():
                path = Path(tmp) / f"{name}.npz"
                np.savez(path, **{**sample, **changes})
                unusual.append(["--input", str(path)])
            # The shared model knows a single shape. Give it a spread like that of the real data.
            state = torch.load(self.folder / "cnn_42.pt", map_location="cpu", weights_only=True)
            state["stats"]["airfoil_y_std"] = [[0.03] * 199 + [0.00005]] * 2
            torch.save(state, Path(tmp) / "cnn_42.pt")
            for options in usual + unusual:
                with self.subTest(options=options), redirect_stderr(io.StringIO()) as errors:
                    predict.main(["--weights", tmp, *options])
                    self.assertEqual("no shapes like this one" in errors.getvalue(), options in unusual)

    def test_unfinished_weights_give_a_warning(self) -> None:
        # The shared model was trained for one epoch. Pretend that the plan had one epoch, then two.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn_42.pt"
            state = torch.load(self.folder / path.name, map_location="cpu", weights_only=True)
            for epochs, expected in ((1, []), (2, ["weights from epoch 1 of 2"])):
                state["recipe"]["epochs"] = epochs
                torch.save(state, path)
                with self.subTest(epochs=epochs), redirect_stderr(io.StringIO()) as errors:
                    predict.main(["--weights", tmp])
                    warnings = re.findall(r"weights from epoch \d+ of \d+", errors.getvalue())
                    self.assertEqual(warnings, expected)

    def test_cpu_benchmark_reports_both_model_sizes(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            predict.main(["--weights", str(self.folder), "--both", "--benchmark"])
        for text in (
            f"PyTorch {torch.__version__}",
            f"CPU intra-op threads: {torch.get_num_threads()}",
            "CPU latency",
            "462,454 parameters",
            "528,758 parameters",
            "ms",
        ):
            self.assertIn(text, output.getvalue())

    def test_batch_evaluation_omits_maps_by_default(self) -> None:
        cases = read_cases(self.folder, "train")
        models, stats = inference.load_pair(self.folder, seed=42)
        self.assertEqual(set(models), {"cnn", "self_attention"})
        for model in models.values():
            outputs = inference.predict(
                model, stats, cases["airfoil_y"], cases["flow_params"], x_le=cases["x_le"]
            )
            self.assertEqual(set(outputs), {"cp", "cf", "coeffs"})
            self.assertEqual(outputs["coeffs"].shape, (2, 2))

    def test_prediction_requires_eval_mode(self) -> None:
        # In training mode, dropout would make the predictions random.
        cases = read_cases(self.folder, "val")
        model, stats = inference.load_model(self.folder)
        model.train()
        with self.assertRaisesRegex(ValueError, "model.eval"):
            inference.predict(model, stats, cases["airfoil_y"], cases["flow_params"], x_le=cases["x_le"])
        self.assertTrue(model.training)

    def test_prediction_rejects_collapsed_chord_in_a_batch(self) -> None:
        cases = read_cases(self.folder, "train")
        model, stats = inference.load_model(self.folder)
        # A leading edge below one can still collapse adjacent float32 nodes.
        cases["x_le"][1] = 0.9999
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            inference.predict(model, stats, cases["airfoil_y"], cases["flow_params"], x_le=cases["x_le"])

    def test_pair_rejects_custom_architectures(self) -> None:
        # Label a checkpoint as a model of another size. It does not belong to this experiment.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(self.folder / "cnn_42.pt", folder / "cnn_42.pt")
            path = folder / "self_attention_42.pt"
            state = torch.load(self.folder / path.name, map_location="cpu", weights_only=True)
            for config in ({"n_coeffs": 1}, {"encoder_channels": (16, 24, 32)}):
                state["model_kwargs"] = {"attention": True, **config}
                torch.save(state, path)
                with self.subTest(config=config), self.assertRaisesRegex(ValueError, "architecture"):
                    inference.load_pair(folder)

    def test_requested_maps_must_be_per_head_and_finite(self) -> None:
        # Replace the network with a fake one that returns a missing map, a map with the wrong
        # shape or a map full of NaN.
        cases = read_cases(self.folder, "val")
        model, stats = inference.load_model(self.folder, attention=True)
        field = torch.zeros(1, 2, len(CHEBYSHEV))
        maps = torch.full((1, 4, len(CHEBYSHEV), len(CHEBYSHEV)), float("nan"))
        for weights in (None, maps[:, 0], maps):
            with (
                self.subTest(shape=None if weights is None else weights.shape),
                patch.object(model, "forward", return_value=(field, field, torch.zeros(1, 2), weights)),
                self.assertRaisesRegex(ValueError, "weights"),
            ):
                inference.predict(
                    model,
                    stats,
                    cases["airfoil_y"],
                    cases["flow_params"],
                    x_le=cases["x_le"],
                    return_weights=True,
                )

    def test_nonfinite_prediction_cannot_be_exported(self) -> None:
        # Put NaN into the weights. The command must fail and write no file.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn_42.pt"
            state = torch.load(self.folder / path.name, map_location="cpu", weights_only=True)
            state["model"]["stage1.conv.weight"].fill_(float("nan"))
            torch.save(state, path)
            output = path.with_suffix(".npz")
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
                predict.main(["--weights", tmp, "--save", str(output)])
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("Non-finite", errors.getvalue())
            self.assertFalse(output.exists())

    def test_damaged_weights_are_refused(self) -> None:
        # Change one byte in the middle of the weights. PyTorch alone would load this file.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn_42.pt"
            content = bytearray((self.folder / path.name).read_bytes())
            content[len(content) // 2] ^= 1
            path.write_bytes(content)
            with self.assertRaisesRegex(ValueError, "cnn_42.pt is damaged"):
                inference.load_model(path.parent)

    def test_incomplete_checkpoints_are_refused(self) -> None:
        # Files from another project, or from a model with other layers, need a clear message.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn_42.pt"
            state = torch.load(self.folder / path.name, map_location="cpu", weights_only=True)
            for message, content in {
                "plain PyTorch weights": path,
                "model configuration": [1, 2],
                "normalization statistics": {key: state[key] for key in state if key != "stats"},
                "best-epoch metadata": {key: state[key] for key in state if key != "epoch"},
                "fit the layers": {**state, "model": {}},
            }.items():
                torch.save(content, path)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    inference.load_model(path.parent)

    def test_pair_requires_matching_recipes(self) -> None:
        # Pretend that one of the two models was trained with another number of epochs.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(self.folder / "cnn_42.pt", folder / "cnn_42.pt")
            path = folder / "self_attention_42.pt"
            state = torch.load(self.folder / path.name, map_location="cpu", weights_only=True)
            state["recipe"]["epochs"] = 99
            torch.save(state, path)
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
                predict.main(["--weights", tmp, "--both"])
            self.assertEqual(failure.exception.code, 2)
            self.assertRegex(errors.getvalue(), "Seed 42.*recipe")
            with self.assertRaisesRegex(ValueError, "Seed 42.*recipe"):
                evaluation.evaluate(self.folder, folder, [42], "val")
            del state["recipe"]
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "recipe"):
                inference.load_pair(folder)

    def test_evaluation_requires_matching_recipes_across_seeds(self) -> None:
        # Seed 43 is a valid pair by itself, but its settings differ from those of seed 42.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("cnn", "self_attention"):
                path = self.folder / f"{name}_42.pt"
                shutil.copyfile(path, folder / path.name)
                state = torch.load(path, map_location="cpu", weights_only=True)
                state["seed"] = 43
                state["recipe"]["epochs"] = 99
                state["completed_epochs"] = 99
                torch.save(state, folder / f"{name}_43.pt")
            with self.assertRaisesRegex(ValueError, "Seed 43.*recipe"):
                evaluation.evaluate(self.folder, folder, [42, 43], "val")

    def test_rejects_obsolete_loss_and_per_station_scales(self) -> None:
        # Imitate files from older versions of this project.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn_42.pt"
            state = torch.load(self.folder / path.name, map_location="cpu", weights_only=True)
            for change in ({"loss": "supervised_v2"}, {"loss_weights": {"cp": 1.0}}):
                torch.save({**state, "recipe": {**state["recipe"], **change}}, path)
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "loss recipe"):
                    inference.load_model(path.parent)
            state["stats"]["cp_scale"] = [1.0] * len(CHEBYSHEV)
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "cp_scale"):
                inference.load_model(path.parent)

    def test_incomplete_later_fit_is_rejected_before_loading_test_cases(self) -> None:
        # The synthetic test file is intentionally absent. Reading it before
        # checking every pair would raise FileNotFoundError instead.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("cnn", "self_attention"):
                state = torch.load(self.folder / f"{name}_42.pt", map_location="cpu", weights_only=True)
                state["recipe"]["epochs"] = 2
                for seed in (42, 43):
                    state["seed"] = seed
                    state["completed_epochs"] = 1 if (seed, name) == (43, "self_attention") else 2
                    torch.save(state, folder / f"{name}_{seed}.pt")
            with self.assertRaisesRegex(ValueError, "Seed 43.*completed"):
                evaluation.evaluate(self.folder, folder, [42, 43], "test")

    def test_bad_progress_cannot_qualify_for_a_one_epoch_comparison(self) -> None:
        # The recipe has one epoch, so only the number 1 is a valid progress. True equals 1 in
        # Python but must be refused.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(self.folder / "cnn_42.pt", folder / "cnn_42.pt")
            path = folder / "self_attention_42.pt"
            state = torch.load(self.folder / path.name, map_location="cpu", weights_only=True)
            for value in (True, 0, 2):
                torch.save({**state, "completed_epochs": value}, path)
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "training progress"):
                    inference.load_pair(folder)
            del state["completed_epochs"]
            torch.save(state, path)
            inference.load_model(folder, attention=True)
            with self.assertRaisesRegex(ValueError, "has not completed"):
                inference.load_pair(folder)

    def test_renamed_training_case_cannot_be_scored_as_test_data(self) -> None:
        # Copy a training case under the name of the test case. It must be recognized by its
        # content.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            write_training_cases(data)
            shutil.copyfile(data / "a.npz", data / "held_out.npz")
            with self.assertRaisesRegex(ValueError, "Duplicate geometry and flow"):
                evaluation.evaluate(data, self.folder, [42], "test")

    def test_changed_validation_data_rejected_before_loading_test_cases(self) -> None:
        # Replace the validation case after training. The fingerprint must notice it.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            manifest = write_training_cases(data)
            write_fixture(data, manifest["full_val"][0], 8)
            with self.assertRaisesRegex(ValueError, "data fingerprint"):
                evaluation.evaluate(data, self.folder, [42], "test")

    def test_changed_model_code_is_noticed_before_loading_test_cases(self) -> None:
        # A model without its activation functions still accepts the old weights.
        with (
            patch("neurafoil.model.F.gelu", lambda x, approximate="none": x),
            self.assertRaisesRegex(ValueError, "Restore the code"),
        ):
            evaluation.evaluate(self.folder, self.folder, [42], "test")

    def test_rejects_mislabeled_checkpoint(self) -> None:
        # Save the CNN under the name of another variant and another seed.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("self_attention_42.pt", "cnn_43.pt"):
                shutil.copyfile(self.folder / "cnn_42.pt", folder / name)
            with self.assertRaisesRegex(ValueError, "variant"):
                inference.load_model(folder, attention=True)
            with self.assertRaisesRegex(ValueError, "seed"):
                inference.load_model(folder, seed=43)

    def test_rejects_obsolete_or_nonboolean_attention_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "self_attention_42.pt"
            state = torch.load(self.folder / path.name, map_location="cpu", weights_only=True)
            for value in ("pool", 1):
                state["model_kwargs"]["attention"] = value
                torch.save(state, path)
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "variant"):
                    inference.load_model(path.parent, attention=True)

    def test_requires_leading_edge_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn_42.pt"
            state = torch.load(self.folder / path.name, map_location="cpu", weights_only=True)
            del state["stats"]["x_le_range"]
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "x_le_range"):
                inference.load_model(path.parent)

    def test_missing_checkpoint_explains_how_to_train(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copyfile(self.folder / "cnn_42.pt", Path(tmp) / "cnn_42.pt")
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
                predict.main(["--weights", tmp, "--both"])
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("self_attention_42.pt", errors.getvalue())
            self.assertIn("study.py", errors.getvalue())
