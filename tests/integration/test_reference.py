"""Reproduce the archived partition only when the underlying arrays agree."""

import json
import tempfile
import unittest
from pathlib import Path

from neurafoil.data.io import case_checksum, read_case, read_cases, read_manifest
from neurafoil.provenance import data_fingerprint, split_fingerprint
from scripts.prepare_reference import prepare_reference
from tests.fixtures import write_fixture, write_training_cases


class ReferenceTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.data, self.results, self.output = root / "data", root / "results", root / "copy"
        self.data.mkdir()
        self.results.mkdir()
        self.splits = write_training_cases(self.data)
        write_fixture(self.data, "held_out", 8)
        manifest = self.data / "manifest.json"
        (self.results / "splits.json").write_bytes(manifest.read_bytes())
        train, val = read_cases(self.data, "train"), read_cases(self.data, "val")
        plan = {
            "data_sha256": data_fingerprint(self.data, train, val),
            "preprocessing": {"validation_seed": 42},
        }
        (self.results / "run.json").write_text(json.dumps(plan), encoding="utf-8")
        digest = split_fingerprint(self.splits["full_test"], read_cases(self.data, "test"))
        (self.results / "test.csv").write_text(f"split_sha256\n{digest}\n", encoding="utf-8")

    def test_reorders_a_checked_dataset_without_modifying_it(self) -> None:
        hashes = {p.stem: case_checksum(read_case(p)) for p in self.data.glob("*.npz")}
        changed = {**self.splits, "full_val": ["held_out"], "full_test": ["v"], "case_sha256": hashes}
        path = self.data / "manifest.json"
        path.write_text(json.dumps(changed), encoding="utf-8")
        prepare_reference(self.data, self.output, self.results)
        self.assertEqual(read_manifest(self.output / "manifest.json", prepared=True), self.splits)
        self.assertEqual(json.loads(path.read_bytes()), changed)
        with self.assertRaises(FileExistsError):
            prepare_reference(self.data, self.output, self.results)

    def test_rejects_modified_arrays_even_without_per_case_checksums(self) -> None:
        for name, message in (("held_out", "Test arrays"), ("a", "Training or validation arrays")):
            with self.subTest(case=name):
                write_fixture(self.data, name, 12)
                with self.assertRaisesRegex(ValueError, message):
                    prepare_reference(self.data, self.output, self.results)
                self.assertFalse(self.output.exists())
