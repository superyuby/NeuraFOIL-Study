"""Round-trip the reference bundle using a miniature study."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch

from neurafoil.cli import study
from scripts import package_weights as release
from tests.fixtures import write_fixture, write_training_cases


class PackageWeightsTest(unittest.TestCase):
    def test_only_verified_best_weights_are_exported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            write_training_cases(data)
            write_fixture(data, "held_out", 14)
            run = data / "study"
            counts = {"full_train": 2, "full_val": 1, "full_test": 1}
            with patch.object(study, "EXPECTED_COUNTS", counts), patch.object(study, "EPOCHS", 1):
                study.main(["--data", tmp, "--out", str(run), "--seeds", "42"])

            output = data / "bundle.zip"
            with patch.object(release, "RESULTS", run):
                release.package_weights(run, output)
                checksum = output.with_suffix(".zip.sha256").read_text(encoding="utf-8")
                self.assertEqual(checksum, f"{hashlib.sha256(output.read_bytes()).hexdigest()}  bundle.zip\n")
                with ZipFile(output) as archive:
                    self.assertCountEqual(
                        archive.namelist(),
                        ["cnn_42.pt", "self_attention_42.pt", "run.json", "test.csv", "AirfRANS-NOTICE.txt"],
                    )
                    self.assertIn(
                        b"https://opendatacommons.org/licenses/odbl/1-0/", archive.read("AirfRANS-NOTICE.txt")
                    )
                    archive.extractall(data / "restored")
                restored = data / "restored"
                self.assertEqual(release.reference_archive(restored), output.read_bytes())
                with self.assertRaises(FileExistsError):
                    release.package_weights(run, output)

                for path in restored.glob("*.pt"):
                    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
                    checkpoint["stats"]["unrelated"] = 1.0
                    torch.save(checkpoint, path)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    release.reference_archive(restored)

                path = run / "cnn_42.pt"
                checkpoint = torch.load(path, weights_only=True, map_location="cpu")
                next(iter(checkpoint["model"].values())).add_(1)
                torch.save(checkpoint, path)
                with self.assertRaisesRegex(ValueError, "cnn_42.pt does not match"):
                    release.package_weights(run, data / "bad.zip")
                self.assertFalse((data / "bad.zip").exists())
