"""Write paired field and force comparisons for the CNN and self-attention variants.

This file turns the numbers from evaluation.py into files: a readable report (.md) and tables
(.csv) that you can open in a spreadsheet.
"""

import csv
import math
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .metrics import PAIRED_METRICS, ErrorArrays, Row, paired_interval

# Internal name of each metric -> the text shown in the report.
FIELD_METRICS = {
    "cp_chord": "Chord-weighted Cp MAE",
    "cf_chord": "Chord-weighted Cf MAE",
    "cl_pressure": "Pressure lift MAE vs integrated CFD pressure",
    "cl_from_cp": "Pressure lift MAE vs total CFD lift",
    "cd_from_fields": "Integrated drag MAE vs total CFD drag",
    "cd_gap": "Mean absolute gap between integrated and direct drag",
}
METRICS = {
    "cp": "Cp MAE",
    "cf": "Cf MAE",
    "cp_peak": "Leading-edge suction peak MAE",
    "cl": "Cl MAE",
    "cd": "Cd MAE",
    "cd_p95": "95th percentile of absolute Cd error",
    "cd_high": "Cd MAE above 12.5° absolute incidence",
    **FIELD_METRICS,
}


def _validate(split: str, rows: list[Row], differences: ErrorArrays, names: list[str]) -> list[int]:
    """Check that the per-case differences reproduce every reported paired MAE gap.

    The report uses two sources: the table with one score per model, and the differences per case.
    They must tell the same story.

    Args:
        split: "val" or "test".
        rows: The table with one row per model.
        differences: The paired differences, [seeds, cases] per quantity.
        names: The case names.

    Returns:
        The seeds, in the order of the rows.

    Raises:
        ValueError: If something is missing or does not fit together.
    """
    # There are always two rows per seed, one for each variant.
    if split not in ("val", "test") or not rows or len(rows) % 2:
        raise ValueError("Expected paired rows for val or test")
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Expected distinct, nonempty case names")
    if set(differences) != set(PAIRED_METRICS):
        raise ValueError("Expected paired Cp, Cf, Cl and Cd differences")
    for key, values in differences.items():
        if values.shape != (len(rows) // 2, len(names)) or not np.isfinite(values).all():
            raise ValueError(f"Expected finite {key} differences with shape [seeds, cases]")

    # Older reports omit exploratory metrics. For new reports, require the full group.
    # Splits without steep angles can omit cd_high.
    fields = rows[0].keys()
    required = {"split", "seed", "variant", "grid", "geometry_stats"} | (
        METRICS.keys() - {"cd_high"} - FIELD_METRICS.keys()
    )
    if FIELD_METRICS.keys() & fields:
        required.update(FIELD_METRICS)
    if not required <= fields or any(row.keys() != fields for row in rows):
        raise ValueError("Incomplete or inconsistent metric columns")
    diagnostics = fields & {"far_cp", "far_cf"}
    if diagnostics and (split != "val" or len(diagnostics) != 2):
        raise ValueError("Both distant responses belong only in the validation report")
    # These columns must be the same in all rows. For example, all models must be scored on the
    # same cases and trained with the same data.
    shared = fields & {
        "completed_epochs",
        "loss",
        "cp_scale",
        "cf_scale",
        "cl_scale",
        "cd_scale",
        "training_source_sha256",
        "training_data_sha256",
        "evaluation_source_sha256",
        "split_sha256",
    }
    for row in rows:
        if row["split"] != split or any(row[k] != rows[0][k] for k in ("grid", "geometry_stats")):
            raise ValueError("All rows must use the same split, grid and normalization")
        for key in shared:
            if row[key] != rows[0][key]:
                raise ValueError(f"Inconsistent {key} across comparison rows")
        # An error is an absolute value, so it can never be negative.
        for key in (fields & METRICS.keys()) | diagnostics:
            value = float(row[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Expected a finite, nonnegative {key} value")

    # Take the rows two by two: first the CNN, then self-attention with the same seed.
    seeds: list[int] = []
    for index in range(len(rows) // 2):
        cnn, attention = rows[2 * index : 2 * index + 2]
        seed = cnn["seed"]
        if (cnn["variant"], attention["variant"]) != ("cnn", "self_attention"):
            raise ValueError("Expected CNN then self-attention for each seed")
        if not isinstance(seed, int) or seed in seeds or attention["seed"] != seed:
            raise ValueError("Expected a distinct, matched seed for each pair")
        # Compute the gap in two ways, from the table and from the individual cases. Both must
        # give the same number, apart from tiny rounding.
        for key, values in differences.items():
            delta = float(attention[key]) - float(cnn[key])
            if not math.isclose(delta, values[index].mean(), abs_tol=1e-12):
                raise ValueError(f"Case differences disagree with {key} MAEs for seed {seed}")
        seeds.append(seed)
    return seeds


def mean_scores(rows: list[Row]) -> Iterator[tuple[str, float, float, str, str]]:
    """Average each metric over the seeds and compare the two variants.

    Args:
        rows: The table with one row per model, CNN and self-attention in turn.

    Yields:
        The metric name, the CNN mean, the self-attention mean, the change in percent as text, and
        for how many seeds self-attention had the lower error, for example "1 of 3".
    """
    for key in METRICS:
        if key in rows[0]:
            # The rows alternate between CNN and self-attention. reshape(-1, 2) puts each pair on
            # one line, so averaging over axis 0 gives one mean per variant.
            pairs = np.array([float(row[key]) for row in rows]).reshape(-1, 2)
            cnn, attention = pairs.mean(axis=0)
            # One seed can dominate the mean, so also count the seeds that improved.
            wins = int((pairs[:, 1] < pairs[:, 0]).sum())
            # For example, 0.5 instead of 1.0 gives "-50.00%". This is impossible if the CNN error
            # is 0.
            change = f"{100 * (attention / cnn - 1):+.2f}%" if cnn else "n/a"
            yield key, cnn, attention, change, f"{wins} of {len(pairs)}"


def _sensitivity(rows: list[Row]) -> list[str]:
    """Describe the validation perturbation without treating its magnitude as accuracy.

    Args:
        rows: The table with one row per model.

    Returns:
        The lines of the report section about the nose bump test.
    """
    lines = [
        "",
        "## Sensitivity to a leading-edge perturbation",
        "",
        (
            "A smooth bump on the upper surface peaks at 0.001 chord within ξ < 0.10. "
            "Flow and station coordinates stay fixed. Values are mean absolute prediction changes "
            "on both surfaces at ξ ≥ 0.70, in physical units. They measure sensitivity only."
        ),
        "",
        "| Seed | Variant | Mean absolute Cp change | Mean absolute Cf change |",
        "|---:|---|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['seed']} | {row['variant']} | {row['far_cp']:.6g} | {row['far_cf']:.6g} |")
    return lines


def write_comparison(
    folder: Path,
    split: str,
    rows: list[Row],
    differences: ErrorArrays,
    names: list[str],
) -> None:
    """Write a Markdown report, per-model scores and paired Cp, Cf, Cl and Cd CSVs.

    Existing reports are never overwritten with different content.

    Args:
        folder: Where to write the files.
        split: "val" or "test".
        rows: The table with one row per model. CNN and self-attention alternate within each seed.
        differences: Self-attention minus CNN absolute errors in physical units, with a row per
            seed and a column per case.
        names: The case names, in the order of the columns.

    Raises:
        FileExistsError: If a report with other content is already there.
    """
    seeds = _validate(split, rows, differences, names)
    folder.mkdir(parents=True, exist_ok=True)
    # Write everything to a temporary folder first.
    #
    # Finish rendering before publishing anything. A repeat may fill a missing
    # file, but must never mix the results of two different evaluations.
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp)
        _render(staging, split, rows, differences, names, seeds)
        files = [*sorted(staging.glob("*.csv")), staging / f"{split}.md"]
        # Compare all files with existing ones before moving any of them. If one is different,
        # stop here with everything untouched.
        for source in files:
            target = folder / source.name
            if target.is_symlink() or (target.exists() and target.read_bytes() != source.read_bytes()):
                raise FileExistsError(
                    f"Existing report differs at {target}. Preserve it and use a new folder."
                )
        # Now move the new files to their place.
        for source in files:
            target = folder / source.name
            if not target.exists():
                source.replace(target)


def _render(
    folder: Path,
    split: str,
    rows: list[Row],
    differences: ErrorArrays,
    names: list[str],
    seeds: list[int],
) -> None:
    """Render one complete report in a private staging directory.

    The report is built as a list of lines, which are joined at the end. Lines that start with "|"
    form a table in Markdown.

    Args:
        folder: The temporary folder to write to.
        split: "val" or "test".
        rows: The table with one row per model.
        differences: The paired differences, [seeds, cases] per quantity.
        names: The case names.
        seeds: The seeds, in the order of the rows.
    """
    title = "Validation" if split == "val" else "Test"
    lines = [
        f"# {title} results for CNN and self-attention",
        "",
        (
            f"Evaluated {len(names)} cases on the {rows[0]['grid']} grid with "
            f"{rows[0]['geometry_stats']} geometry normalization. Both variants use mean pooling."
        ),
        "",
        (
            "Cp and Cf MAEs are the co-primary metrics. Each station on each surface has equal weight. "
            "The suction peak error compares minimum Cp over ξ ≤ 0.10 separately on each surface, "
            "then averages absolute differences across surfaces and cases."
        ),
        "",
        "Change is relative to the CNN mean over seeds. Negative changes favor self-attention.",
        "",
        "| Metric | CNN | Self-attention | Change | Seeds favoring self-attention |",
        "|---|---:|---:|---:|---:|",
    ]
    # First table: the average score of each variant.
    for key, cnn, attention, change, wins in mean_scores(rows):
        if key == "cp_chord":
            lines.extend(
                [
                    "",
                    "## Exploratory field checks",
                    "",
                    (
                        "Chord weighting integrates absolute error along the normalized chord. "
                        "Pressure lift excludes viscous lift. The drag gap measures agreement between "
                        "the model's two estimates, independently of CFD accuracy."
                    ),
                    "",
                    "| Metric | CNN | Self-attention | Change | Seeds with lower values |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
        lines.append(f"| {METRICS[key]} | {cnn:.8f} | {attention:.8f} | {change} | {wins} |")
    lines.extend(
        [
            "",
            "## Paired errors",
            "",
            (
                "Each difference is self-attention minus CNN. Each 95% interval resamples cases 5,000 times "
                "after averaging differences across seeds. It is conditional on these fits and excludes "
                "variation from retraining. One seed alone can push an interval away from zero, so also "
                "check the differences per seed."
            ),
            "",
            "| Metric | Mean difference | 95% case bootstrap interval |",
            "|---|---:|---:|",
        ]
    )
    # Second table: the paired differences with their 95% intervals.
    for key in PAIRED_METRICS:
        delta, low, high = paired_interval(differences[key])
        lines.append(f"| {METRICS[key]} | {delta:+.8f} | [{low:+.8f}, {high:+.8f}] |")
    # Third table: the difference for each seed separately.
    lines.extend(["", "| Seed | Δ Cp MAE | Δ Cf MAE | Δ Cl MAE | Δ Cd MAE |", "|---:|---:|---:|---:|---:|"])
    for index, seed in enumerate(seeds):
        deltas = " | ".join(f"{differences[key][index].mean():+.8f}" for key in PAIRED_METRICS)
        lines.append(f"| {seed} | {deltas} |")
    lines.extend(["", "Cases with lower error after averaging paired differences across seeds", ""])
    for key in ("cp", "cf"):
        count = np.count_nonzero(differences[key].mean(axis=0) < 0)
        lines.append(f"- {METRICS[key]} fell on {count} of {len(names)} cases.")
    if split == "val":
        lines.extend(
            ["", "Each checkpoint minimized validation loss, so these scores reflect model selection."]
        )
    if "far_cp" in rows[0]:
        lines.extend(_sensitivity(rows))

    # Now write the CSV files and collect links to them for the end of the report. First the table
    # with one row per model.
    links = [f"[Per-model scores]({split}.csv)"]
    with (folder / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # Then one file per quantity, with one row per case and one column per seed. ".T" swaps rows
    # and columns, because the array has one row per seed.
    for key in PAIRED_METRICS:
        path = folder / f"{split}_{key}.csv"
        links.append(f"[Per-case {key.capitalize()} differences]({path.name})")
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv_out = csv.writer(stream, lineterminator="\n")
            csv_out.writerow(["case", *(f"seed_{seed}" for seed in seeds), f"mean_delta_{key}"])
            for name, values in zip(names, differences[key].T, strict=True):
                csv_out.writerow([name, *values, values.mean()])
    lines.extend(["", " · ".join(links)])
    report = folder / f"{split}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
