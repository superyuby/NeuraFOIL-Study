"""Headless Matplotlib figures for sampling, dataset coverage and model predictions."""

from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .data.grid import CHEBYSHEV, UNIFORM, physical_stations
from .data.io import read_cases
from .data.naca import RE_MAX, RE_MIN, generate_naca_geometry

NAVY = "#162c43"
TEAL = "#006f79"
RUST = "#ad4b21"


def _style(ax: Axes) -> None:
    """Apply the shared grid and axis styles."""
    ax.set_axisbelow(True)
    ax.grid(color="#e0e7eb", lw=0.75)
    ax.tick_params(colors=NAVY, length=0, pad=5, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _save(fig: Figure, path: Path) -> None:
    """Render in memory so a drawing error cannot leave a partial output file."""
    buffer = BytesIO()
    fig.savefig(buffer, format=path.suffix[1:].lower(), dpi=160, facecolor="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(buffer.getbuffer())


def plot_sampling(path: Path, *, naca: str = "2412") -> None:
    """Compare Chebyshev and uniform spacing over the same physical chord interval."""
    sample = generate_naca_geometry(naca, CHEBYSHEV)
    x = physical_stations(CHEBYSHEV, sample["x_le"])
    uniform = physical_stations(UNIFORM, sample["x_le"])
    upper, lower = sample["airfoil_y"]
    fig = Figure(figsize=(11, 6.6))
    fig.text(0.06, 0.912, "Chebyshev–Lobatto sampling", fontsize=19, weight="bold", color=NAVY)
    fig.text(
        0.94, 0.915, f"NACA {naca}   /   {len(x)} stations per surface", ha="right", fontsize=11, color=NAVY
    )

    profile = fig.add_axes((0.07, 0.635, 0.86, 0.225))
    profile.set_aspect("equal")
    profile.set_axis_off()
    profile.margins(x=0.005, y=0.04)
    profile.fill_between(x, lower, upper, color="#e1f3f2")
    profile.vlines(x, lower, upper, lw=0.6, color="#91c6c6")
    profile.plot(x, upper, x, lower, color=TEAL, lw=0.8, marker="o", ms=2.0, mew=0)
    profile.axhline(0, color=NAVY, ls="--", lw=0.7, alpha=0.6)

    nose = fig.add_axes((0.09, 0.125, 0.36, 0.315))
    spacing = fig.add_axes((0.58, 0.125, 0.36, 0.315))
    for ax in (nose, spacing):
        _style(ax)
        ax.set_xlabel("Chordwise position   x/c", color=NAVY, labelpad=7)
    edge = x[0] + 0.05 * (x[-1] - x[0])
    nose.set_title("First 5% of the chord", loc="left", fontsize=12, color=NAVY, weight="bold", pad=12)
    nose.set_ylabel("Surface height   y/c", color=NAVY, labelpad=7)
    nose.set_xlim(x[0] - 0.001, edge + 0.001)
    visible = x <= edge
    comparison = uniform[uniform <= edge]
    # Draw the complete 5% interval, even if its boundary falls between stations.
    outline = np.append(x[visible], edge)
    for surface in (upper, lower):
        nose.plot(outline, np.interp(outline, x, surface), color=TEAL, lw=1.0)
        nose.plot(x[visible], surface[visible], "o", color=TEAL, ms=3.8, mew=0)
        nose.plot(comparison, np.interp(comparison, x, surface), "o", ms=6.5, mec=RUST, mfc="none", mew=1.35)
    nose.margins(y=0.09)
    spacing.set_title(
        "Gap between adjacent stations", loc="left", fontsize=12, color=NAVY, weight="bold", pad=12
    )
    spacing.set_ylabel("Gap  (% of chord)", color=NAVY, labelpad=7)
    spacing.set_xlim(x[0], x[-1])
    for grid, color, style in ((x, TEAL, "-"), (uniform, RUST, "--")):
        midpoints = (grid[1:] + grid[:-1]) / 2
        spacing.plot(midpoints, 100 * np.diff(grid), color=color, ls=style, lw=2)
    spacing.set_ylim(bottom=0)
    fig.legend(
        [
            Line2D([], [], color=TEAL, marker="o", lw=2),
            Line2D([], [], color=RUST, marker="o", mfc="white", ls="--", lw=2),
        ],
        [
            f"Chebyshev–Lobatto   ·   {visible.sum()} stations in the first 5%",
            f"Uniform   ·   {len(comparison)} stations in the first 5%",
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.565),
        ncol=2,
        frameon=False,
        labelcolor=NAVY,
    )
    _save(fig, path)


def plot_dataset(folder: Path, path: Path) -> None:
    """Plot incidence and Reynolds number by split in physical units.

    Raise ValueError if the splits use different chord grids.
    """
    fig = Figure(figsize=(10.7, 6.2))
    ax = fig.add_axes((0.09, 0.13, 0.86, 0.645))
    _style(ax)
    fig.text(0.06, 0.905, "AirfRANS flow conditions", fontsize=19, weight="bold", color=NAVY)
    grid = None
    count = 0
    for split, label, color, marker in (
        ("train", "Training", "#6587a7", "o"),
        ("val", "Validation", RUST, "s"),
        ("test", "Test", TEAL, "^"),
    ):
        # Plot coverage without reading targets from the test split.
        cases = read_cases(folder, split, fields=("flow_params",))
        if grid is not None and not np.array_equal(grid, cases["station_grid"]):
            raise ValueError("Dataset splits have different chord grids")
        grid = cases["station_grid"]
        flow = cases["flow_params"]
        angle = np.degrees(np.arctan2(flow[:, 0], flow[:, 1]))
        reynolds = RE_MIN + flow[:, 2] * (RE_MAX - RE_MIN)
        count += len(flow)
        ax.scatter(
            reynolds / 1e6,
            angle,
            label=f"{label}   {len(flow):,}",
            color=color,
            marker=marker,
            s=19 if split == "train" else 34,
            alpha=0.6 if split == "train" else 0.95,
            linewidths=0.5,
            edgecolors="white",
        )
    ax.set_xlabel("Reynolds number   (millions)", color=NAVY, labelpad=8)
    ax.set_ylabel("Angle of attack   (°)", color=NAVY, labelpad=8)
    fig.text(0.95, 0.908, f"{count:,} simulations", fontsize=11, ha="right", color=NAVY)
    fig.legend(loc="center", bbox_to_anchor=(0.5, 0.843), ncol=3, frameon=False, labelcolor=NAVY)
    _save(fig, path)


def _attention_map(ax: Axes, x: np.ndarray, maps: np.ndarray) -> None:
    """Average [heads, target, source] weights over heads, with one row per target."""
    if maps.ndim != 3 or not len(maps) or maps.shape[1:] != (len(x), len(x)):
        raise ValueError("Expected attention maps with shape [heads, target stations, source stations]")
    weights = maps.mean(axis=0)
    # Clip extreme weights near the nose and tail for contrast. Sparse maps can
    # have a zero 98th percentile.
    peak = np.max(weights)
    limit = np.percentile(weights, 98) or peak or 1.0
    # A regular image grid would place the clustered Chebyshev stations at equal intervals.
    mesh = ax.pcolormesh(
        x, x, weights, shading="nearest", cmap="viridis", vmin=0, vmax=limit, rasterized=True
    )
    ax.set_aspect("equal")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(x[0], x[-1])
    ax.set_xlabel("Source station (key)   x/c", color=NAVY)
    ax.set_ylabel("Target station (query)   x/c", color=NAVY)
    ax.set_title(
        f"Encoder self-attention   ·   mean of {len(maps)} heads",
        loc="left",
        fontsize=11,
        color=NAVY,
        weight="bold",
        pad=10,
    )
    ax.tick_params(colors=NAVY, length=0, pad=5, labelsize=9)
    extend = "max" if peak > limit else "neither"
    scale = ax.figure.colorbar(mesh, ax=ax, fraction=0.046, pad=0.045, extend=extend)
    scale.set_label("Attention weight", color=NAVY)
    scale.ax.tick_params(colors=NAVY, labelsize=9)
    scale.outline.set_visible(False)


def plot_prediction(
    title: str, sample: dict[str, np.ndarray], results: dict[str, dict[str, np.ndarray]], path: Path
) -> None:
    """Save surface traces by model and the station attention map when available."""
    colors = {"cnn": RUST, "self_attention": TEAL}
    labels = {"cnn": "CNN", "self_attention": "CNN + self-attention"}
    x = physical_stations(sample["station_grid"], sample["x_le"])
    maps = results.get("self_attention", {}).get("weights")
    if maps is None:
        fig = Figure(figsize=(10.7, 5.3), facecolor="white")
        fig.subplots_adjust(left=0.07, right=0.975, top=0.70, bottom=0.18, wspace=0.23)
        pressure, friction = fig.subplots(1, 2)
    else:
        fig = Figure(figsize=(12, 7.4), facecolor="white")
        grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.12))
        fig.subplots_adjust(left=0.065, right=0.93, top=0.76, bottom=0.135, hspace=0.58, wspace=0.25)
        pressure, friction = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
        _attention_map(fig.add_subplot(grid[:, 1]), x, maps)
    fig.text(0.06, 0.924, "NeuraFOIL   /   " + title, fontsize=18, color=NAVY, weight="bold")
    for i, (name, out) in enumerate(results.items()):
        color = colors[name]
        cl, cd = out["coeffs"]
        fig.text(
            0.06 + 0.46 * i,
            0.86,
            f"{labels[name]}     Cl {cl:.4f}    Cd {cd:.6f}",
            fontsize=12,
            color=color,
            weight="bold",
        )
        for side, style in enumerate(("-", "--")):
            pressure.plot(x, out["cp"][side], ls=style, color=color, lw=1.6)
            friction.plot(x, 1000 * out["cf"][side], ls=style, color=color, lw=1.6)
    for ax, label in [
        (pressure, "Pressure coefficient  ·  Cp"),
        (friction, "Drag-direction wall shear  ·  Cf × 10³"),
    ]:
        ax.set_title(label, loc="left", fontsize=11, color=NAVY, weight="bold", pad=10)
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("Chordwise position   x/c", color=NAVY)
        _style(ax)
    # Aerodynamic convention plots suction (negative Cp) upwards.
    pressure.invert_yaxis()
    fig.legend(
        [Line2D([], [], color=NAVY, ls=style) for style in ("-", "--")],
        ["Upper surface", "Lower surface"],
        frameon=False,
        loc="lower center",
        ncol=2,
        fontsize=10,
    )
    _save(fig, path)
