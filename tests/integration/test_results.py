"""Check the published numbers without downloading AirfRANS or running a model."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

from neurafoil.metrics import Row
from neurafoil.report import mean_scores

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def read_scores(split: str) -> list[Row]:
    with (RESULTS / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


class RecordedResultsTest(unittest.TestCase):
    def test_same_six_checkpoints_and_recorded_split(self) -> None:
        run = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
        splits = json.loads((RESULTS / "splits.json").read_text(encoding="utf-8"))
        self.assertEqual({key: len(names) for key, names in splits.items()}, run["counts"])
        digest = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, run["split_ids_sha256"])

        fits = [(str(seed), variant) for seed in run["seeds"] for variant in run["variants"]]
        val, test = read_scores("val"), read_scores("test")
        self.assertEqual(len({row["weights_sha256"] for row in val}), 6)
        for fit, left, right in zip(fits, val, test, strict=True):
            for row, split in [(left, "val"), (right, "test")]:
                self.assertEqual(row["split"], split)
                self.assertEqual((row["seed"], row["variant"]), fit)
                self.assertEqual(row["training_source_sha256"], run["source_sha256"])
                self.assertEqual(row["training_data_sha256"], run["data_sha256"])
            for key in ["weights_sha256", "best_epoch", "best_val_loss"]:
                self.assertEqual(left[key], right[key])

    def test_readme_table_matches_test_scores(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        scores = {
            key: (cnn, attention, change, wins)
            for key, cnn, attention, change, wins in mean_scores(read_scores("test"))
        }
        for label in ["Cp", "Cf", "Cl", "Cd"]:
            cnn, attention, change, wins = scores[label.lower()]
            percent = change.replace("-", "−")
            self.assertIn(f"({label}) | {cnn:.8f} | {attention:.8f} | {percent} | {wins} |", readme)
