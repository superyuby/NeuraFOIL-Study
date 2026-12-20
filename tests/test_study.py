"""The smoke test trains both variants without the private CFD dataset."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import compare
import predict
import train
from data import read_split
from model import AirfoilCpNet
from naca import X_GRID, generate_naca_sample


def write_fixture(folder, name, angle):
    sample = generate_naca_sample("2412", X_GRID, angle, 3e6)
    y = sample["airfoil_y"]
    np.savez(
        folder / f"{name}.npz",
        **sample,
        cp=y * angle,
        cf=y * 0.001,
        coeffs=np.array([angle * 0.1, 0.01 + angle**2 / 1e4]),
    )


class StudyTest(unittest.TestCase):
    def test_paired_initialization(self):
        torch.manual_seed(42)
        mean = AirfoilCpNet(attention=False).eval()
        state = torch.get_rng_state()
        torch.manual_seed(42)
        pool = AirfoilCpNet(attention=True).eval()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(pool.state_dict().keys() - mean.state_dict().keys(), {"scalar_head.pool.query"})
        for key, tensor in mean.state_dict().items():
            self.assertTrue(torch.equal(tensor, pool.state_dict()[key]))
        for model, count in [(mean, 462454), (pool, 462582)]:
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
        inputs = torch.randn(2, 5, 200), torch.randn(2, 3)
        original, variant = mean(*inputs, return_weights=True), pool(*inputs, return_weights=True)
        torch.testing.assert_close(original, variant, rtol=1e-5, atol=1e-6)
        variant[2].sum().backward()
        self.assertGreater(pool.scalar_head.pool.query.grad.abs().sum().item(), 0)

    def test_bundled_predictions(self):
        sample = generate_naca_sample("2412", X_GRID, 5, 3e6)
        for use, expected in [(False, [0.712548, 0.0111292]), (True, [0.727389, 0.0107060])]:
            model, stats = predict.load_model(attention=use)
            outputs = predict.predict(model, stats, sample["airfoil_y"][None], sample["flow_params"][None])
            self.assertEqual(outputs["cp"].shape, (1, 2, 200))
            self.assertEqual(outputs["cf"].shape, (1, 2, 200))
            torch.testing.assert_close(outputs["coeffs"][0], torch.tensor(expected), atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(outputs["weights"].sum(1), torch.ones(1))
            self.assertEqual(bool(outputs["weights"].max() > outputs["weights"].min()), use)

    def test_flags_and_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for flag, name in [("--no-attention", "mean"), ("--attention", "attention")]:
                output = folder / f"{name}.npz"
                predict.main([flag, "--save", str(output)])
                with np.load(output) as result:
                    self.assertIn(f"{name}_weights", result)
            shutil.copyfile(predict.WEIGHTS / "mean_42.pt", folder / "attention_42.pt")
            with self.assertRaisesRegex(ValueError, "variant"):
                predict.load_model(folder, attention=True)

    def test_training_is_independent_of_test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = {"full_train": ["a", "b"], "full_val": ["v"], "full_test": ["held_out"]}
            (folder / "manifest.json").write_text(json.dumps(manifest))
            for name, angle in [("a", -1), ("b", 6), ("v", 4)]:
                write_fixture(folder, name, angle)
            # The held-out case does not exist until both models have finished.
            for flag in ("--attention", "--no-attention"):
                train.main(["--data", tmp, "--out", tmp, "--epochs", "1", "--batch", "2", flag])
            write_fixture(folder, "held_out", 14)
            rows = compare.compare(folder, folder, [42], "test")
            self.assertEqual([r["pool"] for r in rows], ["mean", "attention"])
            self.assertTrue(all(np.isfinite(row["cd_high"]) for row in rows))
            manifest["full_test"] = ["a"]
            (folder / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "overlap"):
                read_split(folder, "train")
