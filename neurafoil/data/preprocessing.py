"""Convert native AirfRANS wall faces to fixed-size samples for both models.

Every simulation has its own number of wall points at its own positions. A neural network needs
the same layout every time. So for each case we:

- split the wall points into the upper and the lower surface,
- turn pressure and friction into Cp and Cf, which have no units,
- interpolate everything to the same 200 stations,
- save the result as one .npz file (a zip file with NumPy arrays).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import tempfile
import zlib
from pathlib import Path

import numpy as np

from .grid import CHEBYSHEV, FloatArray, physical_stations
from .io import case_checksum, read_manifest
from .naca import build_flow_params
from .openfoam import WallFields, read_openfoam

logger = logging.getLogger(__name__)

# How "thick" the air is, in m²/s. We need it to compute the Reynolds number.
#
# AirfRANS SST uses a one-metre chord and kinematic pressure relative to zero.
KINEMATIC_VISCOSITY = 1.56e-5
# In chord units, so this is 0.1% of the chord.
#
# Wall samples are face centres, so allow a small offset from either endpoint.
EDGE_TOLERANCE = 0.001


def split_cases(manifest: Path, seed: int = 42) -> dict[str, list[str]]:
    """Reserve 10% of full_train for validation. Never resample full_test.

    The three groups have different jobs. The model learns from the training cases. The validation
    cases tell us which epoch was best. The test cases are used once at the very end, to get an
    honest score.

    Args:
        manifest: The original AirfRANS manifest.json.
        seed: Starting number for the random choice.

    Returns:
        The case names under "full_train", "full_val" and "full_test".

    Raises:
        ValueError: If there are too few cases or a name has an unknown form.
    """
    source = read_manifest(manifest, prepared=False)
    train, test = source["full_train"], source["full_test"]
    if len(train) < 2:
        raise ValueError("Need at least two training cases to reserve validation data")
    if any(not name.startswith("airFoil2D_SST_") for name in train + test):
        raise ValueError("Expected AirfRANS SST case names")
    # Sort first and then shuffle with a fixed seed. This gives the same split every time, even if
    # the manifest lists the cases in another order.
    shuffled = sorted(train)
    np.random.default_rng(seed).shuffle(shuffled)
    # 10% of the cases, but at least one.
    n_val = max(1, round(0.1 * len(train)))
    return {"full_train": sorted(shuffled[n_val:]), "full_val": sorted(shuffled[:n_val]), "full_test": test}


def _resample(x: FloatArray, values: FloatArray, target: FloatArray) -> FloatArray:
    """Sort one surface, average coincident face centres and extend the nearest edge value.

    Args:
        x: The position of each wall face, [faces].
        values: One column per quantity (height, Cp, Cf), [faces, quantities].
        target: The 200 stations where we want to know the values.

    Returns:
        One row per quantity, [quantities, 200].

    Raises:
        ValueError: If the faces do not reach from the nose to the tail.
    """
    # np.unique sorts the positions and removes doubles. "inverse" tells us to which unique
    # position each original point belongs, and "counts" how many points share it.
    stations, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    # The points must reach from the nose to the tail. Otherwise we would have to invent data for
    # the missing part.
    if len(stations) < 2 or not np.allclose(stations[[0, -1]], target[[0, -1]], atol=EDGE_TOLERANCE, rtol=0):
        raise ValueError("Each surface must span the mapped nose to the unit trailing edge")
    # Average the points that share the same position: add them all up, then divide by how many
    # there were. np.add.at is needed because a normal "+=" would count repeated positions only
    # once.
    means = np.zeros((len(stations), values.shape[1]), dtype=np.float64)
    np.add.at(means, inverse.ravel(), values)
    means /= counts[:, None]
    # Linear interpolation: draw straight lines between the known points and read the value at
    # each station. Beyond the first or last point, np.interp repeats the edge value.
    return np.stack([np.interp(target, stations, field) for field in means.T]).astype(np.float32)


def prepare_case(name: str, wall: WallFields) -> dict[str, FloatArray]:
    """Sample y, Cp and drag-direction wall shear on the full airfoil.

    This turns one simulation into the arrays that we save and train on.

    The first two numeric tokens of an AirfRANS SST name give freestream speed in m/s and angle of
    attack in degrees. "Freestream" is the undisturbed air far away from the airfoil. OpenFOAM
    area vectors point out of the fluid, so their vertical component is negative on the upper
    surface. Each section starts at its most upstream wall face. The shared parameter station_grid and the
    case-specific x_le together recover the physical stations.

    Args:
        name: The case name, which contains the speed and the angle.
        wall: The raw wall fields of this case.

    Returns:
        The arrays of one prepared case: station_grid, x_le, airfoil_y, flow_params, cp, cf and coeffs.

    Raises:
        ValueError: If the data is incomplete or physically impossible.
    """
    # Example: "airFoil2D_SST_67.783_-2.041_..." means 67.783 m/s at -2.041 degrees.
    speed, angle = map(float, name.removeprefix("airFoil2D_SST_").split("_")[:2])
    if not math.isfinite(speed) or speed <= 0 or not math.isfinite(angle):
        raise ValueError("Invalid freestream conditions")
    # Check that all arrays describe the same faces and contain normal numbers.
    n = len(wall.pressure)
    vectors = (wall.centers, wall.area_vectors, wall.shear)
    if not n or wall.pressure.shape != (n,) or any(v.shape != (n, 3) for v in vectors):
        raise ValueError("Inconsistent wall field shapes")
    if not all(np.isfinite(a).all() for a in (*vectors, wall.pressure, [wall.cl, wall.cd])):
        raise ValueError("Non-finite wall data")
    # The vertical part of the area arrow tells us which surface a face belongs to. A face with no
    # vertical part could be either one, so stop in that case.
    ny = wall.area_vectors[:, 1]
    if np.any(np.all(wall.area_vectors == 0, axis=1)):
        raise ValueError("A zero-area wall face has no surface normal")
    if np.any(ny == 0):
        raise ValueError("Cannot assign a vertical wall face to the upper or lower surface")
    # The nose is the point furthest to the left, so the one with the smallest x.
    x_le = np.asarray(np.min(wall.centers[:, 0]), dtype=np.float32)
    if x_le > EDGE_TOLERANCE:
        raise ValueError("Missing wall faces near the nominal leading edge")
    # The real x positions of our 200 stations for this airfoil.
    target = physical_stations(CHEBYSHEV, x_le)
    # An arrow of length 1 that points along the wind. Drag is the force in this direction.
    alpha = math.radians(angle)
    drag = np.array([math.cos(alpha), math.sin(alpha), 0.0])
    # The dynamic pressure, which is the "strength" of the wind. Dividing by it gives numbers
    # without units that can be compared between different speeds.
    q = 0.5 * speed**2
    cp = wall.pressure.astype(np.float64) / q
    # "@" is the dot product here. It keeps only the part of the friction along the wind.
    #
    # OpenFOAM reports the traction on the fluid. The force on the body has the opposite sign.
    cf = -(wall.shear @ drag) / q
    # Put height, Cp and Cf side by side: one row per face, one column per quantity. Then do the
    # two surfaces separately: ny < 0 is the upper one, ny > 0 the lower one.
    fields = np.column_stack((wall.centers[:, 1], cp, cf)).astype(np.float32)
    upper, lower = [_resample(wall.centers[side, 0], fields[side], target) for side in (ny < 0, ny > 0)]
    # Face centres on opposite sides of a rounded nose need not coincide.
    # Close sub-millimetre gaps at the first node only, keeping both field traces.
    if abs(upper[0, 0] - lower[0, 0]) <= 1e-4:
        upper[0, 0] = lower[0, 0] = (upper[0, 0] + lower[0, 0]) / 2
    # The upper surface must never be below the lower one.
    if np.any(upper[0] < lower[0]):
        raise ValueError("Upper and lower surfaces cross")
    # Combine the surfaces (upper first) and split the result by quantity again. Each of these
    # three arrays has shape [2 surfaces, 200 stations].
    y, pressure, friction = np.stack((upper, lower), axis=1)
    return {
        "station_grid": CHEBYSHEV,
        "x_le": x_le,
        "airfoil_y": y,
        # Speed / viscosity is the Reynolds number here, because the chord is exactly 1 metre.
        "flow_params": build_flow_params(angle, speed / KINEMATIC_VISCOSITY),
        "cp": pressure,
        "cf": friction,
        "coeffs": np.array([wall.cl, wall.cd], dtype=np.float32),
    }


def preprocess(
    source: Path, output: Path, *, surface_cache: Path | None = None, seed: int = 42
) -> dict[str, int]:
    """Build a complete dataset in a new directory, publishing it only after all cases succeed.

    All files are first written to a temporary folder. That folder gets its final name only when
    everything worked. If something fails halfway, the temporary folder is deleted, so you never
    end up with an incomplete dataset that looks complete.

    Args:
        source: The folder with the original AirfRANS cases.
        output: The new folder for the prepared cases.
        surface_cache: A folder with already extracted wall fields, to skip the slow files.
        seed: Starting number for the random choice of validation cases.

    Returns:
        How many cases each group has.

    Raises:
        FileExistsError: If the output folder already exists.
        ValueError: If a case cannot be converted. The message starts with its name.
    """
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. {output} already exists")
    # Import this only when needed, because it requires the optional Pydantic package.
    if surface_cache is not None:
        try:
            from .cache import read_cached_wall
        except ImportError as exc:
            raise ValueError(
                "--surface-cache requires Pydantic 2. Omit it to read OpenFOAM directly."
            ) from exc
    manifest = source / "manifest.json"
    # A hash is a short fingerprint of a file. If the file changes by even one character, the
    # fingerprint changes too. We save it to know later which list of cases was used.
    source_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    splits = split_cases(manifest, seed)
    hashes: dict[str, str] = {}
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        for split, names in splits.items():
            for index, name in enumerate(names, 1):
                # Show progress for the first case, every 50th case and the last one.
                if index == 1 or index % 50 == 0 or index == len(names):
                    logger.info("%s %d/%d", split, index, len(names))
                try:
                    # Read the simulation, convert it, take its fingerprint and save it.
                    if surface_cache is None:
                        wall = read_openfoam(source / name)
                    else:
                        wall = read_cached_wall(surface_cache / f"{name}.npz")
                    sample = prepare_case(name, wall)
                    hashes[name] = case_checksum(sample)
                    np.savez_compressed(
                        staging / f"{name}.npz",
                        station_grid=sample["station_grid"],
                        x_le=sample["x_le"],
                        airfoil_y=sample["airfoil_y"],
                        flow_params=sample["flow_params"],
                        cp=sample["cp"],
                        cf=sample["cf"],
                        coeffs=sample["coeffs"],
                    )
                except (ValueError, KeyError, IndexError, OSError, EOFError, zlib.error) as exc:
                    # Repeat the error with the case name in front, so you know which case is
                    # broken.
                    raise ValueError(f"{name}: {exc}") from exc
        # Write down how this dataset was made, next to the lists of cases.
        metadata = {
            "grid": "chebyshev",
            "coordinates": "x_le + (1 - x_le) * station_grid",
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
        # Everything worked, so give the folder its final name.
        staging.rename(output)
    return {key: len(cases) for key, cases in splits.items()}
