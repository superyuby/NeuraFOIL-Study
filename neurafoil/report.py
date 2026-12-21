"""Write paired field and force comparisons for the CNN and self-attention variants."""

import csv
import math
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .metrics import PAIRED_METRICS, ErrorArrays, Row, paired_interval

METRICS = {
    "cp": "Cp MAE",
    "cf": "Cf MAE",
    "cp_peak": "Leading-edge suction peak MAE",
    "cl": "Cl MAE",
    "cd": "Cd MAE",
    "cd_p95": "95th percentile of absolute Cd error",
    "cd_high": "Cd MAE above 12.5° absolute incidence",
}


def _validate(split: str, rows: list[Row], differences: ErrorArrays, names: list[str]) -> list[int]:
    """Check that the per-case differences reproduce every reported paired MAE gap."""
    if split not in ("val", "test") or not rows or len(rows) % 2:
        raise ValueError("Expected paired rows for val or test")
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Expected distinct, nonempty case names")
    if set(differences) != set(PAIRED_METRICS):
        raise ValueError("Expected paired Cp, Cf and Cd differences")
    for key, values in differences.items():
        if values.shape != (len(rows) // 2, len(names)) or not np.isfinite(values).all():
            raise ValueError(f"Expected finite {key} differences with shape [seeds, cases]")

    fields = rows[0].keys()
    required = {"split", "seed", "variant", "grid", "geometry_stats"} | (METRICS.keys() - {"cd_high"})
    if not required <= fields or any(row.keys() != fields for row in rows):
        raise ValueError("Incomplete or inconsistent metric columns")
    diagnostics = fields & {"far_cp", "far_cf"}
    if diagnostics and (split != "val" or len(diagnostics) != 2):
        raise ValueError("Both distant responses belong only in the validation report")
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
        for key in (fields & METRICS.keys()) | diagnostics:
            value = float(row[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Expected a finite, nonnegative {key} value")

    seeds: list[int] = []
    for index in range(len(rows) // 2):
        cnn, attention = rows[2 * index : 2 * index + 2]
        seed = cnn["seed"]
        if (cnn["variant"], attention["variant"]) != ("cnn", "self_attention"):
            raise ValueError("Expected CNN then self-attention for each seed")
        if not isinstance(seed, int) or seed in seeds or attention["seed"] != seed:
            raise ValueError("Expected a distinct, matched seed for each pair")
        for key, values in differences.items():
            delta = float(attention[key]) - float(cnn[key])
            if not math.isclose(delta, values[index].mean(), abs_tol=1e-12):
                raise ValueError(f"Case differences disagree with {key} MAEs for seed {seed}")
        seeds.append(seed)
    return seeds


def mean_scores(rows: list[Row]) -> Iterator[tuple[str, float, float, str]]:
    """Yield each metric, its two seed means and the percentage change from CNN."""
    for key in METRICS:
        if key in rows[0]:
            cnn, attention = np.array([float(row[key]) for row in rows]).reshape(-1, 2).mean(axis=0)
            change = f"{100 * (attention / cnn - 1):+.2f}%" if cnn else "n/a"
            yield key, cnn, attention, change


def _sensitivity(rows: list[Row]) -> list[str]:
    """Describe the validation perturbation without treating its magnitude as accuracy."""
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
    """Write a Markdown report, per-model scores and paired Cp, Cf and Cd CSVs.

    Rows alternate CNN and self-attention within each seed. Each matrix has a
    row per seed and a column per case in the supplied order. Differences are
    self-attention minus CNN absolute errors in physical units.
    """
    seeds = _validate(split, rows, differences, names)
    folder.mkdir(parents=True, exist_ok=True)
    # Finish rendering before publishing anything. A repeat may fill a missing
    # file, but must never mix the results of two different evaluations.
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp)
        _render(staging, split, rows, differences, names, seeds)
        files = [*sorted(staging.glob("*.csv")), staging / f"{split}.md"]
        for source in files:
            target = folder / source.name
            if target.is_symlink() or (target.exists() and target.read_bytes() != source.read_bytes()):
                raise FileExistsError(
                    f"Existing report differs at {target}. Preserve it and use a new folder."
                )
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
    """Render one complete report in a private staging directory."""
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
        "Each metric is averaged across seeds. Negative changes favor self-attention.",
        "",
        "| Metric | CNN | Self-attention | Change |",
        "|---|---:|---:|---:|",
    ]
    for key, cnn, attention, change in mean_scores(rows):
        lines.append(f"| {METRICS[key]} | {cnn:.8f} | {attention:.8f} | {change} |")
    lines.extend(
        [
            "",
            "## Paired errors",
            "",
            (
                "Each difference is self-attention minus CNN. Each 95% interval resamples cases 5,000 times "
                "after averaging differences across seeds. It is conditional on these fits and excludes "
                "variation from retraining."
            ),
            "",
            "| Metric | Mean difference | 95% case bootstrap interval | Seeds with lower error |",
            "|---|---:|---:|---:|",
        ]
    )
    for key in PAIRED_METRICS:
        values = differences[key]
        delta, low, high = paired_interval(values)
        wins = int((values.mean(axis=1) < 0).sum())
        lines.append(
            f"| {METRICS[key]} | {delta:+.8f} | [{low:+.8f}, {high:+.8f}] | {wins} of {len(seeds)} |"
        )
    lines.extend(["", "| Seed | Δ Cp MAE | Δ Cf MAE | Δ Cd MAE |", "|---:|---:|---:|---:|"])
    for index, seed in enumerate(seeds):
        deltas = " | ".join(f"{differences[key][index].mean():+.8f}" for key in PAIRED_METRICS)
        lines.append(f"| {seed} | {deltas} |")
    if split == "val":
        lines.extend(
            ["", "Each checkpoint minimized validation loss, so these scores reflect model selection."]
        )
    if "far_cp" in rows[0]:
        lines.extend(_sensitivity(rows))

    links = [f"[Per-model scores]({split}.csv)"]
    with (folder / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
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
