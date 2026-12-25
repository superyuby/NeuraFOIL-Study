"""Check the published numbers without downloading AirfRANS or running a model."""

import csv
import hashlib
import json
import math
import statistics
import unittest
from decimal import Decimal
from pathlib import Path

from neurafoil.metrics import Row
from neurafoil.report import FIELD_METRICS, mean_scores

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def read_scores(split: str) -> list[Row]:
    with (RESULTS / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def percent_change(cnn: float, attention: float) -> str:
    return f"{100 * (attention / cnn - 1):.1f}%".replace("-", "−")


def plain_mae(value: float) -> str:
    """Keep three significant digits, including trailing zeros, without an exponent."""
    return format(Decimal(f"{value:#.3g}"), "f")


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
        rows = read_scores("test")
        scores = {key: (cnn, attention, wins) for key, cnn, attention, _, wins in mean_scores(rows)}
        labels = {"Cp": "Pressure", "Cf": "Wall shear", "Cl": "Direct lift", "Cd": "Direct drag"}
        for label, quantity in labels.items():
            key = label.lower()
            cnn, attention, wins = scores[key]
            scale = 100_000 if key in {"cf", "cd"} else 1
            units = ", 10⁻⁵" if scale != 1 else ""
            cells = []
            for i, mean in enumerate((cnn, attention)):
                sd = statistics.stdev(float(row[key]) for row in rows[i::2])
                cells.append(f"{mean * scale:#.3g} ± {sd * scale:#.2g}")
            change = percent_change(cnn, attention)
            self.assertIn(
                f"| {quantity} ({label}{units}) | {cells[0]} | {cells[1]} | {change} | {wins} |",
                readme.splitlines(),
            )

    def test_supplementary_results_match_the_archived_fits(self) -> None:
        rows = read_scores("supplementary")
        reference = read_scores("val") + read_scores("test")
        self.assertEqual(len({row["evaluation_source_sha256"] for row in rows}), 1)
        for row, original in zip(rows, reference, strict=True):
            for key in ["split", "seed", "variant", "weights_sha256", "split_sha256"]:
                self.assertEqual(row[key], original[key])
            for key in FIELD_METRICS:
                self.assertTrue(0 <= float(row[key]) < math.inf)

    def test_supplementary_tables_match_scores(self) -> None:
        rows = read_scores("supplementary")
        docs = (ROOT / "docs" / "reproducing.md").read_text(encoding="utf-8").splitlines()
        readme = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        labels = {
            "cp_chord": "Cp weighted by chord",
            "cf_chord": "Cf weighted by chord",
            "cl_pressure": "Pressure lift vs CFD pressure lift",
            "cl_from_cp": "Pressure lift vs total CFD lift",
            "cd_from_fields": "Integrated drag vs total CFD drag",
            "cd_gap": "Integrated vs direct drag",
        }
        summaries = {
            "cp_chord": "Pressure (Cp), chord-weighted",
            "cf_chord": "Wall shear (Cf), chord-weighted",
            "cl_pressure": "Lift from pressure alone (Cl)",
            "cd_from_fields": "Drag from pressure and wall shear (Cd)",
        }
        self.assertEqual(labels.keys(), FIELD_METRICS.keys())
        for key, label in labels.items():
            val = [float(row[key]) for row in rows if row["split"] == "val"]
            test = [float(row[key]) for row in rows if row["split"] == "test"]
            cnn, attention = statistics.mean(test[::2]), statistics.mean(test[1::2])
            val_change = percent_change(statistics.mean(val[::2]), statistics.mean(val[1::2]))
            test_change = percent_change(cnn, attention)
            self.assertIn(f"| {label} | {val_change} | {cnn:#.3g} | {attention:#.3g} | {test_change} |", docs)
            if key in summaries:
                wins = sum(right < left for left, right in zip(test[::2], test[1::2], strict=True))
                self.assertIn(
                    f"| {summaries[key]} | {plain_mae(cnn)} | {plain_mae(attention)} "
                    f"| {test_change} | {wins} of {len(test) // 2} |",
                    readme,
                )

    def test_direct_and_integrated_errors_against_total_cfd(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        direct = read_scores("test")
        integrated = [row for row in read_scores("supplementary") if row["split"] == "test"]
        for label, key, field in [
            ("Total lift (Cl)", "cl", "cl_from_cp"),
            ("Total drag (Cd)", "cd", "cd_from_fields"),
        ]:
            for variant, model in [("cnn", "CNN"), ("self_attention", "CNN + self-attention")]:
                errors = (
                    statistics.mean(float(row[key]) for row in direct if row["variant"] == variant),
                    statistics.mean(float(row[field]) for row in integrated if row["variant"] == variant),
                )
                cells = [plain_mae(error) for error in errors]
                best = errors.index(min(errors))
                cells[best] = f"**{cells[best]}**"
                self.assertIn(f"| {label} | {model} | {cells[0]} | {cells[1]} |", readme)
