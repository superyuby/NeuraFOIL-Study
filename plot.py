"""Optional prediction figure. Requires Matplotlib."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_prediction(title, sample, results, path):
    colors = {"mean": "#ad4b21", "attention": "#006f79"}
    labels = {"mean": "Promedio", "attention": "Atención"}
    dark = "#162c43"
    x = sample["cp_x"]
    fig = plt.figure(figsize=(10.7, 7.1), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=(0.85, 1))
    fig.subplots_adjust(left=0.082, right=0.968, top=0.738, bottom=0.115, hspace=0.56, wspace=0.27)
    weights, pressure, friction = (
        fig.add_subplot(grid[0, :]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    )
    fig.text(0.06, 0.924, "NeuraFOIL   /   " + title, fontsize=18, color=dark, weight="bold")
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
        weights.plot(x, out["weights"] * len(x), color=color, lw=2)
        for side, style in enumerate(("-", "--")):
            pressure.plot(x, out["cp"][side], ls=style, color=color, lw=1.6)
            friction.plot(x, 1000 * out["cf"][side], ls=style, color=color, lw=1.6)
    for ax, label in [
        (weights, "Peso de cada posición relativo al promedio uniforme"),
        (pressure, "Presión  ·  Cp"),
        (friction, "Fricción en la dirección del flujo  ·  Cf × 10³"),
    ]:
        ax.set_title(label, loc="left", fontsize=11, color=dark, weight="bold", pad=10)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Posición en la cuerda   x/c", color=dark)
        ax.set_axisbelow(True)
        ax.grid(color="#e0e7eb", lw=0.75)
        ax.tick_params(colors=dark, length=0, pad=5, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    pressure.invert_yaxis()
    fig.legend(
        [Line2D([], [], color=dark, ls=style) for style in ("-", "--")],
        ["Extradós", "Intradós"],
        frameon=False,
        loc="lower center",
        ncol=2,
        fontsize=10,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
