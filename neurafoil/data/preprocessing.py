"""Convert native AirfRANS wall faces to fixed-size samples for both models."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import tempfile
from pathlib import Path

import numpy as np

from .grid import CHEBYSHEV, FloatArray, physical_stations
from .io import case_checksum, read_manifest
from .naca import build_flow_params
from .openfoam import WallFields, read_openfoam

logger = logging.getLogger(__name__)

# AirfRANS SST uses a one-metre chord and kinematic pressure relative to zero.
KINEMATIC_VISCOSITY = 1.56e-5
# Wall samples are face centres, so allow a small offset from either endpoint.
EDGE_TOLERANCE = 0.001


def split_cases(manifest: Path, seed: int = 42) -> dict[str, list[str]]:
    """Reserve 10% of full_train for validation. Never resample full_test."""
    source = read_manifest(manifest, prepared=False)
    train, test = source["full_train"], source["full_test"]
    if len(train) < 2:
        raise ValueError("Need at least two training cases to reserve validation data")
    if any(not name.startswith("airFoil2D_SST_") for name in train + test):
        raise ValueError("Expected AirfRANS SST case names")
    shuffled = sorted(train)
    np.random.default_rng(seed).shuffle(shuffled)
    n_val = max(1, round(0.1 * len(train)))
    return {"full_train": sorted(shuffled[n_val:]), "full_val": sorted(shuffled[:n_val]), "full_test": test}


def _resample(x: FloatArray, values: FloatArray, target: FloatArray) -> FloatArray:
    """Sort one surface, average coincident face centres and extend the nearest edge value."""
    stations, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    if len(stations) < 2 or not np.allclose(stations[[0, -1]], target[[0, -1]], atol=EDGE_TOLERANCE, rtol=0):
        raise ValueError("Each surface must span the mapped nose to the unit trailing edge")
    means = np.zeros((len(stations), values.shape[1]), dtype=np.float64)
    np.add.at(means, inverse.ravel(), values)
    means /= counts[:, None]
    return np.stack([np.interp(target, stations, field) for field in means.T]).astype(np.float32)


def prepare_case(name: str, wall: WallFields) -> dict[str, FloatArray]:
    """Sample y, Cp and drag-direction wall shear on the full airfoil.

    The first two numeric tokens of an AirfRANS SST name give freestream speed
    in m/s and angle of attack in degrees. OpenFOAM area vectors point out of
    the fluid, so their vertical component is negative on the upper surface.
    Each section starts at its most upstream wall face. The shared parameter
    cp_x and the case-specific x_le together recover the physical stations.
    """
    speed, angle = map(float, name.removeprefix("airFoil2D_SST_").split("_")[:2])
    if not math.isfinite(speed) or speed <= 0 or not math.isfinite(angle):
        raise ValueError("Invalid freestream conditions")
    n = len(wall.pressure)
    vectors = (wall.centers, wall.area_vectors, wall.shear)
    if not n or wall.pressure.shape != (n,) or any(v.shape != (n, 3) for v in vectors):
        raise ValueError("Inconsistent wall field shapes")
    if not all(np.isfinite(a).all() for a in (*vectors, wall.pressure, [wall.cl, wall.cd])):
        raise ValueError("Non-finite wall data")
    ny = wall.area_vectors[:, 1]
    if np.any(np.all(wall.area_vectors == 0, axis=1)):
        raise ValueError("A zero-area wall face has no surface normal")
    if np.any(ny == 0):
        raise ValueError("Cannot assign a vertical wall face to the upper or lower surface")
    x_le = np.asarray(np.min(wall.centers[:, 0]), dtype=np.float32)
    if x_le > EDGE_TOLERANCE:
        raise ValueError("Missing wall faces near the nominal leading edge")
    target = physical_stations(CHEBYSHEV, x_le)
    alpha = math.radians(angle)
    drag = np.array([math.cos(alpha), math.sin(alpha), 0.0])
    q = 0.5 * speed**2
    cp = wall.pressure.astype(np.float64) / q
    # OpenFOAM reports the traction on the fluid. The force on the body has the opposite sign.
    cf = -(wall.shear @ drag) / q
    fields = np.column_stack((wall.centers[:, 1], cp, cf)).astype(np.float32)
    upper, lower = [_resample(wall.centers[side, 0], fields[side], target) for side in (ny < 0, ny > 0)]
    # Face centres on opposite sides of a rounded nose need not coincide.
    # Close sub-millimetre gaps at the first node only, keeping both field traces.
    if abs(upper[0, 0] - lower[0, 0]) <= 1e-4:
        upper[0, 0] = lower[0, 0] = (upper[0, 0] + lower[0, 0]) / 2
    if np.any(upper[0] < lower[0]):
        raise ValueError("Upper and lower surfaces cross")
    y, pressure, friction = np.stack((upper, lower), axis=1)
    return {
        "cp_x": CHEBYSHEV,
        "x_le": x_le,
        "airfoil_y": y,
        "flow_params": build_flow_params(angle, speed / KINEMATIC_VISCOSITY),
        "cp": pressure,
        "cf": friction,
        "coeffs": np.array([wall.cl, wall.cd], dtype=np.float32),
    }


def preprocess(
    source: Path, output: Path, *, surface_cache: Path | None = None, seed: int = 42
) -> dict[str, int]:
    """Build a complete dataset in a new directory, publishing it only after all cases succeed."""
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. {output} already exists")
    if surface_cache is not None:
        try:
            from .cache import read_cached_wall
        except ImportError as exc:
            raise ValueError(
                "--surface-cache requires Pydantic 2. Omit it to read OpenFOAM directly."
            ) from exc
    manifest = source / "manifest.json"
    source_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    splits = split_cases(manifest, seed)
    hashes: dict[str, str] = {}
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        for split, names in splits.items():
            for index, name in enumerate(names, 1):
                if index == 1 or index % 50 == 0 or index == len(names):
                    logger.info("%s %d/%d", split, index, len(names))
                try:
                    if surface_cache is None:
                        wall = read_openfoam(source / name)
                    else:
                        wall = read_cached_wall(surface_cache / f"{name}.npz")
                    sample = prepare_case(name, wall)
                    hashes[name] = case_checksum(sample)
                    np.savez_compressed(
                        staging / f"{name}.npz",
                        cp_x=sample["cp_x"],
                        x_le=sample["x_le"],
                        airfoil_y=sample["airfoil_y"],
                        flow_params=sample["flow_params"],
                        cp=sample["cp"],
                        cf=sample["cf"],
                        coeffs=sample["coeffs"],
                    )
                except (ValueError, KeyError, IndexError, OSError) as exc:
                    raise ValueError(f"{name}: {exc}") from exc
        metadata = {
            "grid": "chebyshev",
            "coordinates": "x_le + (1 - x_le) * cp_x",
            "stations": len(CHEBYSHEV),
            "validation_seed": seed,
            "source_manifest_sha256": source_hash,
            "kinematic_viscosity": KINEMATIC_VISCOSITY,
            "source": "AirfRANS OF_dataset" if surface_cache is None else "AirfRANS cached wall fields",
        }
        (staging / "manifest.json").write_text(
            json.dumps({**splits, "preprocessing": metadata, "case_sha256": hashes}, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(output)
    return {key: len(cases) for key, cases in splits.items()}
