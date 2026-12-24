"""Check augmentation and paired training on synthetic airfoil data."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import DEFAULT, patch

import numpy as np
import torch

from neurafoil import evaluation, training
from neurafoil.cli import compare, predict, study, train
from neurafoil.data.dataset import Cases, read_split, tensors
from neurafoil.data.grid import CHEBYSHEV
from neurafoil.data.normalization import training_stats
from neurafoil.inference import predict_cases
from neurafoil.model import AirfoilCpNet
from tests.fixtures import write_fixture, write_training_cases


class TrainingTest(unittest.TestCase):
    def test_unavailable_device_leaves_output_free_for_retry(self) -> None:
        # Pretend that this computer has no GPU. The study must stop before it creates its folder.
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "study"
            for name, backend in (("cuda", torch.cuda), ("mps", torch.backends.mps)):
                errors = io.StringIO()
                with (
                    self.subTest(device=name),
                    patch.object(backend, "is_available", return_value=False),
                    patch.object(study, "check_data", return_value={"data_sha256": "example"}),
                    redirect_stderr(errors),
                    redirect_stdout(io.StringIO()),
                    self.assertRaises(SystemExit) as failure,
                ):
                    study.main(["--device", name, "--out", str(output)])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("unavailable", errors.getvalue())
                self.assertFalse(output.exists())

    def test_short_study_runs_the_full_pair_and_both_reports(self) -> None:
        # Run the whole study in miniature: four cases and one epoch. Then resume it, which must
        # not train anything again.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            write_training_cases(data)
            write_fixture(data, "held_out", 14)
            output = data / "study"
            args = ["--data", tmp, "--out", str(output), "--seeds", "42"]
            counts = {"full_train": 2, "full_val": 1, "full_test": 1}
            with patch.object(study, "EXPECTED_COUNTS", counts), patch.object(study, "EPOCHS", 1):
                study.main(args)
                with patch.object(training, "epoch", side_effect=AssertionError("repeated fit")):
                    study.main([*args, "--resume"])
            # Each fit needs one ordinary prediction and one with the nose bump.
            with patch.object(evaluation, "predict_cases", wraps=predict_cases) as calls:
                evaluation.evaluate(data, output, [42], "val")
                self.assertEqual(calls.call_count, 4)
            for name in ("cnn", "self_attention"):
                self.assertTrue((output / f"{name}_42.pt").is_file())
            for split in ("val", "test"):
                self.assertTrue((output / f"{split}.md").is_file())
                for key in ("cp", "cf", "cl", "cd"):
                    self.assertTrue((output / f"{split}_{key}.csv").is_file())
                with (output / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([row["variant"] for row in rows], ["cnn", "self_attention"])
                self.assertEqual("far_cp" in rows[0], split == "val")
                self.assertEqual([row["completed_epochs"] for row in rows], ["1", "1"])
                self.assertEqual(rows[0]["split_sha256"], rows[1]["split_sha256"])
                self.assertNotEqual(rows[0]["weights_sha256"], rows[1]["weights_sha256"])
                self.assertEqual(rows[0]["training_source_sha256"], rows[0]["evaluation_source_sha256"])
                if split == "val":
                    # Reconstruct the selected loss independently from physical-unit errors.
                    for row in rows:
                        expected = sum(
                            weight * float(row[key]) / float(row[f"{key}_scale"])
                            for key, weight in (("cp", 0.4), ("cf", 0.4), ("cl", 0.1), ("cd", 0.1))
                        )
                        np.testing.assert_allclose(
                            float(row["best_val_loss"]), expected, rtol=1e-5, atol=1e-6
                        )

            # Replacing a held-out file under its old name must not replace the first report.
            previous = (output / "test.csv").read_bytes()
            write_fixture(data, "held_out", -9)
            errors = io.StringIO()
            with (
                patch.object(study, "EXPECTED_COUNTS", counts),
                patch.object(study, "EPOCHS", 1),
                redirect_stderr(errors),
                self.assertRaises(SystemExit),
            ):
                study.main([*args, "--resume"])
            self.assertIn("test cases do not match", errors.getvalue())
            self.assertEqual(previous, (output / "test.csv").read_bytes())

    def test_test_subset_waits_for_all_scheduled_pairs(self) -> None:
        # The plan has two seeds but only one is trained. The test score must wait for both.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_training_cases(folder)
            output = folder / "study"
            train.main(["--both", "--epochs", "1", "--data", tmp, "--out", str(output)])
            plan = {"seeds": [42, 43], "variants": ["cnn", "self_attention"]}
            (output / "run.json").write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "cnn_43"):
                compare.compare(folder, output, [42], "test")
            for malformed in (None, {**plan, "seeds": [42, 42]}, {**plan, "seeds": [42, True]}):
                (output / "run.json").write_text(json.dumps(malformed), encoding="utf-8")
                with self.subTest(plan=malformed), self.assertRaisesRegex(ValueError, "Invalid study plan"):
                    compare.compare(folder, output, [42], "test")

    def test_source_edit_during_training_stops_scoring(self) -> None:
        # Pretend that the source code changed while the training was running.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            write_training_cases(data)
            write_fixture(data, "held_out", 14)
            output = data / "study"
            errors = io.StringIO()
            with (
                patch.object(study, "EXPECTED_COUNTS", {"full_train": 2, "full_val": 1, "full_test": 1}),
                patch.object(study, "source_fingerprint", return_value="changed"),
                patch.object(training, "train"),
                patch("neurafoil.evaluation.evaluate") as evaluate,
                redirect_stdout(io.StringIO()),
                redirect_stderr(errors),
                self.assertRaises(SystemExit),
            ):
                study.main(["--data", tmp, "--out", str(output)])
            evaluate.assert_not_called()
            self.assertIn("Source changed", errors.getvalue())

    def test_distant_response_uses_eval_mode_and_preserves_every_input(self) -> None:
        # Move the nose a little. The CNN must not react at the tail, but the attention model
        # must. The input data must stay unchanged.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            write_training_cases(data)
            stats = tensors(training_stats(read_split(data, "train")))
            cases = read_split(data, "val")
        original = {key: value.clone() for key, value in cases.items()}
        for enabled in (False, True):
            torch.manual_seed(42)
            model = AirfoilCpNet(attention=enabled)
            baseline = predict_cases(model.eval(), stats, cases)
            with self.assertRaisesRegex(ValueError, "eval"):
                evaluation._distant_response(model.train(), stats, cases, baseline)
            response = evaluation._distant_response(model.eval(), stats, cases, baseline)
            for key in ("far_cp", "far_cf"):
                if enabled:
                    self.assertGreater(response[key], 0)
                else:
                    self.assertEqual(response[key], 0)
            torch.testing.assert_close(cases, original, rtol=0, atol=0)

    def test_cpu_resume_matches_two_uninterrupted_epochs(self) -> None:
        # Train two epochs without a break, and again with an interruption. Both must end with
        # exactly the same weights. KeyboardInterrupt is what happens when you press Ctrl+C.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_training_cases(folder)

            def run(output: str, *, resume: bool = False) -> None:
                training.train(
                    data=folder,
                    output=folder / output,
                    seeds=[42],
                    variants=(True,),
                    epochs=2,
                    batch=2,
                    device="cpu",
                    save_every=50,
                    resume=resume,
                )

            run("continuous")
            # With nothing published yet, --resume safely restarts from the seed.
            with (
                patch.object(training, "epoch", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                run("resumed")
            self.assertFalse(any((folder / "resumed").iterdir()))
            # Complete training and validation once, then interrupt before epoch two.
            with (
                patch.object(
                    training, "epoch", wraps=training.epoch, side_effect=[DEFAULT, DEFAULT, KeyboardInterrupt]
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                run("resumed", resume=True)
            self.assertTrue((folder / "resumed" / "self_attention_42.resume.pt").is_file())
            with patch.object(training, "epoch", wraps=training.epoch) as passes:
                run("resumed", resume=True)
            self.assertEqual(passes.call_count, 2)

            expected, actual = [
                torch.load(
                    folder / name / "self_attention_42.resume.pt", weights_only=True, map_location="cpu"
                )
                for name in ("continuous", "resumed")
            ]
            self.assertEqual(actual["model_kwargs"], {"attention": True})
            self.assertEqual(actual["seed"], 42)
            self.assertEqual(actual["history"], expected["history"])
            torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)

            for key, wrong in (("seed", 7), ("model_kwargs", {"attention": "pool"})):
                path = folder / "resumed" / "self_attention_42.resume.pt"
                torch.save({**actual, key: wrong}, path)
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "encoder or seed"):
                    run("resumed", resume=True)

    def test_resume_checks_every_seed_before_overwriting_weights(self) -> None:
        # Damage the files of a finished model in several ways. Resume must refuse each time and
        # leave the good weights as they are.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            write_training_cases(data)
            output = data / "study"

            def run(seeds: list[int], *, resume: bool) -> None:
                training.train(
                    data=data,
                    output=output,
                    seeds=seeds,
                    variants=(False,),
                    epochs=1,
                    batch=2,
                    device="cpu",
                    save_every=50,
                    resume=resume,
                )

            run([43], resume=False)
            path = output / "cnn_43.pt"
            original = path.read_bytes()
            best = torch.load(path, weights_only=True)
            with patch.object(training, "_save_checkpoint") as save:
                run([43], resume=True)
                save.assert_not_called()
            snapshot = path.with_suffix(".resume.pt")
            # Change one byte in the middle of each file.
            for file in (path, snapshot):
                content = file.read_bytes()
                half = len(content) // 2
                file.write_bytes(content[:half] + bytes([content[half] ^ 1]) + content[half + 1 :])
                with self.assertRaisesRegex(ValueError, f"{file.name} is damaged"):
                    run([43], resume=True)
                file.write_bytes(content)
            state = torch.load(snapshot, weights_only=True)
            weights = state["best_checkpoint"]["model"]
            changed = {**weights, "stage1.conv.weight": weights["stage1.conv.weight"] + 1}
            for damaged in ({}, changed):
                invalid = {**state["best_checkpoint"], "model": damaged}
                torch.save({**state, "best_checkpoint": invalid}, snapshot)
                with self.assertRaises(ValueError):
                    run([43], resume=True)
                self.assertEqual(path.read_bytes(), original)
            torch.save(state, snapshot)
            # Seed 42 is fresh. A problem with seed 43 must prevent either fit from starting.
            with patch.object(training, "fit") as fit:
                for key, wrong in (
                    ("model_kwargs", {"attention": False, "n_coeffs": 1}),
                    ("recipe", {}),
                    ("completed_epochs", True),
                ):
                    torch.save({**best, key: wrong}, path)
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        run([42, 43], resume=True)
                path.write_bytes(original)
                path.with_suffix(".resume.pt").unlink()
                path.with_suffix(".csv").unlink()
                with self.assertRaisesRegex(FileNotFoundError, "missing"):
                    run([42, 43], resume=True)
                fit.assert_not_called()
            self.assertEqual(path.read_bytes(), original)

    def test_recovery_restores_the_best_weights_for_the_saved_history(self) -> None:
        # Fake validation losses decide which epoch is the best one. In side_effect, DEFAULT means
        # "really run this pass" and a number means "use this as the loss". Training and
        # validation take turns.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_training_cases(folder)

            def run(*, resume: bool = False, batch: int = 2) -> None:
                training.train(
                    data=folder,
                    output=folder,
                    seeds=[42],
                    variants=(False,),
                    epochs=4,
                    batch=batch,
                    device="cpu",
                    save_every=2,
                    resume=resume,
                )

            # The best epoch changes after the snapshot, before the interruption.
            with (
                patch.object(
                    training,
                    "epoch",
                    wraps=training.epoch,
                    side_effect=[DEFAULT, 0.2, DEFAULT, 0.3, DEFAULT, 0.1, KeyboardInterrupt],
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                run()
            best = folder / "cnn_42.pt"
            snapshot = folder / "cnn_42.resume.pt"
            self.assertEqual(torch.load(best, weights_only=True)["epoch"], 3)
            saved = torch.load(snapshot, weights_only=True)
            self.assertEqual(saved["best_checkpoint"]["epoch"], 1)
            self.assertFalse(
                torch.equal(
                    saved["model"]["stage1.conv.weight"],
                    saved["best_checkpoint"]["model"]["stage1.conv.weight"],
                )
            )
            with self.assertRaisesRegex(ValueError, "recipe"):
                run(resume=True, batch=1)
            for key, wrong in (
                ("seed", 7),
                ("model_kwargs", {"attention": True}),
                ("recipe", {}),
                ("stats", {}),
            ):
                mismatched = {**saved["best_checkpoint"], key: wrong}
                torch.save({**saved, "best_checkpoint": mismatched}, snapshot)
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Best checkpoint"):
                    run(resume=True)
                self.assertEqual(torch.load(best, weights_only=True)["epoch"], 3)
            torch.save(saved, snapshot)
            # Replay can have different losses on a nondeterministic backend.
            with patch.object(
                training, "epoch", wraps=training.epoch, side_effect=[DEFAULT, 0.4, DEFAULT, 0.3]
            ):
                run(resume=True)
            restored = torch.load(best, weights_only=True)
            self.assertEqual(restored["epoch"], 1)
            self.assertEqual(restored["completed_epochs"], 4)
            torch.testing.assert_close(restored["model"], saved["best_checkpoint"]["model"], rtol=0, atol=0)
            completed = best.read_bytes()
            torch.save(saved, snapshot)
            with self.assertRaisesRegex(ValueError, "Stale snapshot"):
                run(resume=True)
            self.assertEqual(best.read_bytes(), completed)
            snapshot.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                run(resume=True)

    def test_reflection_in_physical_units_keeps_the_source_case_intact(self) -> None:
        # Force the coin flip to "mirror", undo the scaling, and compare with the original
        # airfoil.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_training_cases(folder)
            samples = read_split(folder, "train")
        original = {key: value[0].clone() for key, value in samples.items()}
        stats = tensors(training_stats(samples))
        dataset = Cases(samples, stats, reflect=True)
        _, plain_flow, plain_cp, plain_cf, plain_coeffs = Cases(samples, stats)[0]
        with patch("neurafoil.data.dataset.torch.rand", return_value=torch.zeros(1)):
            geometry, params, cp, cf, coeffs = dataset[0]
        self.assertLess(float(original["x_le"]), 0)
        expected_x = original["x_le"] + (1 - original["x_le"]) * stats["station_grid"]
        torch.testing.assert_close(geometry[4], expected_x)
        y = geometry[:2] * stats["airfoil_y_std"] + stats["airfoil_y_mean"]
        torch.testing.assert_close(y, -original["airfoil_y"].flip(0))
        for value, key in [(cp, "cp"), (cf, "cf")]:
            physical = value * stats[f"{key}_scale"] + stats[f"{key}_median"]
            torch.testing.assert_close(physical, original[key].flip(0))
        flow = params * stats["flow_std"] + stats["flow_mean"]
        forces = coeffs * stats["coeff_scale"] + stats["coeff_median"]
        torch.testing.assert_close(flow, original["flow_params"] * torch.tensor([-1, 1, 1]))
        torch.testing.assert_close(forces, original["coeffs"] * torch.tensor([-1, 1]))
        torch.testing.assert_close(params, plain_flow * torch.tensor([-1, 1, 1]))
        torch.testing.assert_close(cp, plain_cp.flip(0))
        torch.testing.assert_close(cf, plain_cf.flip(0))
        torch.testing.assert_close(coeffs, plain_coeffs * torch.tensor([-1, 1]))
        for key, value in original.items():
            torch.testing.assert_close(samples[key][0], value, atol=0, rtol=0)

    def test_comparison_rejects_mixed_normalization_within_and_across_seeds(self) -> None:
        # Train two seeds, then change the saved statistics of some models. They can no longer be
        # compared.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_training_cases(folder)
            train.main(
                [
                    "--data",
                    tmp,
                    "--out",
                    tmp,
                    "--epochs",
                    "1",
                    "--batch",
                    "2",
                    "--both",
                    "--seeds",
                    "42",
                    "43",
                ]
            )

            def change_flow_mean(path: Path) -> None:
                checkpoint = torch.load(path, weights_only=True, map_location="cpu")
                checkpoint["stats"]["flow_mean"][0] += 1.0
                torch.save(checkpoint, path)

            # Seed 43 remains internally consistent but differs from seed 42.
            change_flow_mean(folder / "cnn_43.pt")
            change_flow_mean(folder / "self_attention_43.pt")
            report = folder / "val.csv"
            args = ["--data", tmp, "--weights", tmp, "--split", "val", "--csv", str(report)]
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
                compare.main([*args, "--seeds", "42", "43"])
            self.assertEqual(failure.exception.code, 2)
            self.assertRegex(errors.getvalue(), "Seed 43.*normalization")
            self.assertFalse(report.exists())
            compare.main([*args, "--seeds", "42"])
            with report.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["variant"] for r in rows], ["cnn", "self_attention"])

            # Seed 42 now has a mismatch within the pair itself.
            change_flow_mean(folder / "self_attention_42.pt")
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
                predict.main(["--both", "--weights", tmp])
            self.assertEqual(failure.exception.code, 2)
            self.assertRegex(errors.getvalue(), "Seed 42.*normalization")
            with self.assertRaisesRegex(ValueError, "Seed 42.*normalization"):
                compare.compare(folder, folder, [42], "val")

    def test_training_is_independent_of_test_files(self) -> None:
        # Train while the test case does not exist. This proves that training never looks at it.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = write_training_cases(folder)
            # The held-out case does not exist until both models have finished.
            for flag in ("--self-attention", "--no-self-attention"):
                train.main(["--data", tmp, "--out", tmp, "--epochs", "1", "--batch", "2", flag])
            write_fixture(folder, "held_out", 14)
            rows = compare.compare(folder, folder, [42], "test")
            self.assertEqual([r["variant"] for r in rows], ["cnn", "self_attention"])
            self.assertEqual([r["grid"] for r in rows], ["chebyshev", "chebyshev"])
            for row in rows:
                self.assertNotIn("far_cp", row)
                self.assertNotIn("far_cf", row)
            output = folder / "prediction.npz"
            predict.main(["--both", "--weights", tmp, "--save", str(output)])
            with np.load(output) as result:
                np.testing.assert_array_equal(result["station_grid"], CHEBYSHEV)
                self.assertLess(float(result["x_le"]), 0)
                inputs = {key: result[key] for key in ("flow_params", "airfoil_y")}
                missing_nose = folder / "missing_nose.npz"
                np.savez(missing_nose, station_grid=result["station_grid"], **inputs)
                wrong_grid = folder / "wrong_grid.npz"
                uniform = np.linspace(0, 1, len(CHEBYSHEV), dtype=np.float32)
                np.savez(wrong_grid, station_grid=uniform, x_le=result["x_le"], **inputs)
            with self.assertRaises(SystemExit):
                predict.main(["--weights", tmp, "--input", str(missing_nose)])
            with self.assertRaises(SystemExit):
                predict.main(["--both", "--weights", tmp, "--input", str(wrong_grid)])
            self.assertTrue(all(np.isfinite(row["cd_high"]) for row in rows))
            manifest["full_test"] = ["a"]
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap"):
                read_split(folder, "train")
