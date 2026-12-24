"""Small deterministic training and validation fixtures shared across tests.

A fixture is example data for tests. "Deterministic" means that it is the same every time. The
values are made up from simple formulas, so they are not real physics. They only need the right
shape for the code to run.
"""

import json
from pathlib import Path

import numpy as np

from neurafoil.data.grid import CHEBYSHEV
from neurafoil.data.naca import generate_naca_sample


def write_fixture(folder: Path, name: str, angle: float) -> None:
    """Save one fake case: a real NACA 2412 shape with invented pressure, friction and forces.

    The angle also changes the invented results, so every case is different.
    """
    sample = generate_naca_sample("2412", CHEBYSHEV, angle, 3e6)
    y = sample["airfoil_y"]
    np.savez(
        folder / f"{name}.npz",
        station_grid=sample["station_grid"],
        x_le=sample["x_le"],
        airfoil_y=y,
        flow_params=sample["flow_params"],
        cp=y * angle,
        cf=y * 0.001,
        coeffs=np.array([angle * 0.1, 0.01 + angle**2 / 1e4]),
    )


def write_training_cases(folder: Path) -> dict[str, list[str]]:
    """Save two training cases and one validation case, plus the manifest that lists them.

    Keep the test file absent so training fails if it accidentally reads it.
    """
    manifest = {"full_train": ["a", "b"], "full_val": ["v"], "full_test": ["held_out"]}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name, angle in [("a", -1), ("b", 6), ("v", 4)]:
        write_fixture(folder, name, angle)
    return manifest
