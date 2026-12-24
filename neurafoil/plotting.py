"""Headless Matplotlib figures for sampling, dataset coverage and model predictions.

"Headless" means that no window opens. The figures are written directly to a file, so this also
works on a server without a screen.

A few Matplotlib words: a Figure is the whole image, and Axes is one plot inside it. Positions
such as (0.07, 0.635, 0.86, 0.225) are left, bottom, width and height, as fractions of the whole
image.
"""

from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .data.grid import CHEBYSHEV, UNIFORM, physical_stations
from .data.io import read_cases
from .data.naca import RE_MAX, RE_MIN, generate_naca_geometry

# The three main colors. In the prediction plot, teal is self-attention and rust is the CNN.
NAVY = "#162c43"
TEAL = "#006f79"
RUST = "#ad4b21"


def _style(ax: Axes) -> None:
    """Keep the data visible against a light reference grid.

    This gives all plots the same clean look: a light grid behind the data and no frame.

    Args:
        ax: The plot to style.
    """
    ax.set_axisbelow(True)
    ax.grid(color="#e0e7eb", lw=0.75)
    ax.tick_params(colors=NAVY, length=0, pad=5, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _save(fig: Figure, path: Path) -> None:
    """Render before creating the destination, then publish only to a new file.

    Drawing into memory first means that an error while drawing leaves no broken file behind.

    Args:
        fig: The finished figure.
        path: The new file. Its ending decides the format, for example .png.
    """
    buffer = BytesIO()
    fig.savefig(buffer, format=path.suffix[1:].lower(), dpi=160, facecolor="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Mode "xb" creates a new file and fails if it already exists, so nothing is overwritten.
    with path.open("xb") as stream:
        stream.write(buffer.getbuffer())


def plot_sampling(path: Path, *, naca: str = "2412") -> None:
    """Show the actual preprocessing nodes, a nose close-up and adjacent chord intervals.

    This figure explains why we use the Chebyshev grid: it has more points at the nose than an
    evenly spaced grid with the same number of points.

    Both marker sets span the same physical interval from the nose to the trailing edge, so only
    the station spacing differs.

    Args:
        path: The new image file.
        naca: The NACA code of the airfoil to draw.
    """
    # Draw a standard airfoil and place both grids on it.
    sample = generate_naca_geometry(naca, CHEBYSHEV)
    x = physical_stations(CHEBYSHEV, sample["x_le"])
    uniform = physical_stations(UNIFORM, sample["x_le"])
    upper, lower = sample["airfoil_y"]
    fig = Figure(figsize=(11, 6.6))
    fig.text(0.06, 0.912, "Chebyshev–Lobatto sampling", fontsize=19, weight="bold", color=NAVY)
    fig.text(
        0.94, 0.915, f"NACA {naca}   /   {len(x)} stations per surface", ha="right", fontsize=11, color=NAVY
    )

    # Top plot: the whole airfoil, with a dot and a thin vertical line at every station.
    profile = fig.add_axes((0.07, 0.635, 0.86, 0.225))
    profile.set_aspect("equal")
    profile.set_axis_off()
    profile.margins(x=0.005, y=0.04)
    profile.fill_between(x, lower, upper, color="#e1f3f2")
    profile.vlines(x, lower, upper, lw=0.6, color="#91c6c6")
    profile.plot(x, upper, x, lower, color=TEAL, lw=0.8, marker="o", ms=2.0, mew=0)
    profile.axhline(0, color=NAVY, ls="--", lw=0.7, alpha=0.6)

    # The two bottom plots: a close-up of the nose (left) and the spacing (right).
    nose = fig.add_axes((0.09, 0.125, 0.36, 0.315))
    spacing = fig.add_axes((0.58, 0.125, 0.36, 0.315))
    for ax in (nose, spacing):
        _style(ax)
        ax.set_xlabel("Chordwise position   x/c", color=NAVY, labelpad=7)
    # The x position that marks the end of the first 5% of the chord.
    edge = x[0] + 0.05 * (x[-1] - x[0])
    nose.set_title("First 5% of the chord", loc="left", fontsize=12, color=NAVY, weight="bold", pad=12)
    nose.set_ylabel("Surface height   y/c", color=NAVY, labelpad=7)
    nose.set_xlim(x[0] - 0.001, edge + 0.001)
    # Select the stations of each grid that lie in this first part.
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
    # The gap between two neighbors, drawn in the middle between them and shown in percent.
    for grid, color, style in ((x, TEAL, "-"), (uniform, RUST, "--")):
        midpoints = (grid[1:] + grid[:-1]) / 2
        spacing.plot(midpoints, 100 * np.diff(grid), color=color, ls=style, lw=2)
    spacing.set_ylim(bottom=0)
    # One shared legend. The empty Line2D objects only serve as samples of the line styles.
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
    """Plot incidence and Reynolds number from each prepared split in physical units.

    Each dot is one simulation. The plot shows whether the training, validation and test cases
    cover the same range of conditions.

    Args:
        folder: The folder with the prepared cases.
        path: The new image file.

    Raises:
        ValueError: If the splits use different stations.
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
        # Load only the flow conditions. The answers of the test cases stay unread.
        cases = read_cases(folder, split, fields=("flow_params",))
        if grid is not None and not np.array_equal(grid, cases["station_grid"]):
            raise ValueError("Dataset splits have different chord grids")
        grid = cases["station_grid"]
        flow = cases["flow_params"]
        # The angle is stored as sine and cosine. arctan2 turns them back into an angle. The next
        # line undoes the scaling of the Reynolds number.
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
    """Display each target station's distribution over sources, averaged across heads.

    Pick a row of the map: that is the station receiving information. The bright spots in that row
    are the stations it takes most of its information from.

    Args:
        ax: The plot to draw in.
        x: The positions of the stations.
        maps: The attention weights of one airfoil, [heads, target stations, source stations].

    Raises:
        ValueError: If the maps have the wrong shape.
    """
    if maps.ndim != 3 or not len(maps) or maps.shape[1:] != (len(x), len(x)):
        raise ValueError("Expected attention maps with shape [heads, target stations, source stations]")
    weights = maps.mean(axis=0)
    # A few tiny cells at the nose and the tail are far brighter than the rest. If the colors went up
    # to the maximum, almost the whole map would be dark.
    # With sparse attention even the 98th percentile can be zero.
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
    """Save both surface traces and, when available, the encoder's station attention map.

    The attention map only appears if the self-attention model is included.

    Args:
        title: The text above the figure.
        sample: The airfoil and flow used for the prediction.
        results: The predictions of each model, by model name.
        path: The new image file.
    """
    colors = {"cnn": RUST, "self_attention": TEAL}
    labels = {"cnn": "CNN", "self_attention": "CNN + self-attention"}
    x = physical_stations(sample["station_grid"], sample["x_le"])
    maps = results.get("self_attention", {}).get("weights")
    # Without a map: two plots next to each other. With a map: the two plots are stacked on the
    # left and the map fills the right side.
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
    # Draw every model in its own color, and write its lift and drag above the plots.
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
        # Solid line for the upper surface, dashed line for the lower one. Friction values are
        # very small, so show them multiplied by 1000.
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
    # Turn the pressure axis upside down. This is a tradition in aerodynamics: suction (negative
    # Cp) points up, so the upper surface of the airfoil is usually the upper line.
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
