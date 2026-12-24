"""Compare matched models on a shared validation or test split in physical units."""

import argparse
import csv
import json
from pathlib import Path

from neurafoil.cli import INPUT_ERRORS, check_output
from neurafoil.metrics import PAIRED_METRICS, Row, paired_interval
from neurafoil.paths import DEFAULT_DATA, DEFAULT_WEIGHTS
from neurafoil.report import METRICS, mean_scores


def compare(data: Path, folder: Path, seeds: list[int], split: str) -> list[Row]:
    """Report each fitted model and the paired summary in physical units.

    Calculate all scores with evaluate() and print them.

    Args:
        data: The folder with the prepared cases.
        folder: The folder with the trained models.
        seeds: The seeds to compare.
        split: "val" or "test".

    Returns:
        The table with one row per model.
    """
    from neurafoil.evaluation import evaluate

    # "rows" has one line per model. "differences" has self-attention error minus CNN error for
    # every seed and case.
    rows, differences = evaluate(data, folder, seeds, split)
    print(f"{split} | {differences['cp'].shape[1]} cases | {len(seeds)} seeds")
    print(f"Grid {rows[0]['grid']} | Geometry normalization {rows[0]['geometry_stats']}")
    for row in rows:
        print(
            f"{row['seed']} {row['variant']:14} Cp MAE={row['cp']:.8f}  Cf MAE={row['cf']:.8f}  "
            f"Cl MAE={row['cl']:.8f}  Cd MAE={row['cd']:.8f}"
        )
    # A negative difference means that self-attention was better. If the interval does not contain
    # zero, the choice of test cases is unlikely to explain the difference.
    print("Paired differences (self-attention - CNN), conditional on these fits")
    for key in PAIRED_METRICS:
        delta, lo, hi = paired_interval(differences[key])
        print(f"{METRICS[key]} {delta:+.8f}  95% case bootstrap [{lo:+.8f}, {hi:+.8f}]")
    print("Mean scores across seeds (CNN -> self-attention)")
    for key, cnn, attention, change, wins in mean_scores(rows):
        print(f"{key:8} {cnn:.8f} -> {attention:.8f}  {change:>7}  {wins} seeds favor self-attention")
    # Only the validation split has the nose bump test.
    if "far_cp" in rows[0]:
        print("Validation sensitivity to a leading-edge bump (mean absolute change downstream)")
        for row in rows:
            print(f"{row['seed']} {row['variant']:14} Cp={row['far_cp']:.6g}  Cf={row['far_cf']:.6g}")
    return rows


def main(argv: list[str] | None = None) -> None:
    """Check destinations before evaluation and show expected input failures as CLI errors.

    Args:
        argv: The words typed after the command. None reads them from the terminal.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="Default: every seed in run.json, or 42 without that file"
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.csv:
            check_output(args.csv, ".csv")
        if args.seeds is None:
            # One seed alone can mislead, so score all seeds of a study.
            plan = args.weights / "run.json"
            settings = json.loads(plan.read_bytes()) if plan.exists() else {"seeds": [42]}
            if "seeds" not in settings:
                raise ValueError(f"{plan} has no list of seeds. Choose them with --seeds.")
            args.seeds = settings["seeds"]
        rows = compare(args.data, args.weights, args.seeds, args.split)
        if args.csv:
            args.csv.parent.mkdir(exist_ok=True, parents=True)
            # Mode "x" creates a new file and fails if it already exists.
            with args.csv.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
