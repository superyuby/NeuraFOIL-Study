"""Validate the manifest and load prepared NumPy arrays without importing PyTorch.

The manifest (manifest.json) lists which cases belong to training, validation and test. Each case
is one .npz file with the arrays that preprocessing.py saved.

This file is strict on purpose. A damaged or mixed-up case would not crash the training. It would
only make the results a bit wrong, and that is very hard to notice later.
"""

import hashlib
import json
import re
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .grid import N_STATIONS, FloatArray, physical_stations, validate_grid
from .naca import RE_MAX, RE_MIN

# These names remain reserved on Windows even when followed by an extension.
_WINDOWS_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)", re.IGNORECASE)

# The arrays in each case and their expected shapes. "2" stands for upper and lower surface. The
# three flow values are the sine and cosine of the angle and the scaled Reynolds number. The two
# coefficients are lift and drag.
SHAPES = {
    "airfoil_y": (2, N_STATIONS),
    "flow_params": (3,),
    "cp": (2, N_STATIONS),
    "cf": (2, N_STATIONS),
    "coeffs": (2,),
}


def read_manifest(path: Path, *, prepared: bool) -> dict[str, list[str]]:
    """Validate disjoint AirfRANS splits, including validation cases for prepared data.

    "Disjoint" means that no case is in two groups. prepared=True is for our own converted data,
    which has a validation group. The original AirfRANS manifest does not.

    Args:
        path: The manifest.json file.
        prepared: True for our converted data, False for the original AirfRANS files.

    Returns:
        The case names of each group.
    """
    groups, _ = read_manifest_with_checksums(path, prepared=prepared)
    return groups


def read_manifest_with_checksums(
    path: Path, *, prepared: bool
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Read case lists and, for newly prepared data, their expected content hashes.

    A checksum is a short fingerprint of the content of a case. By comparing it later, we notice
    when a file was damaged or replaced.

    Args:
        path: The manifest.json file.
        prepared: True for our converted data, False for the original AirfRANS files.

    Returns:
        The case names of each group, and the checksum of each case. The checksums are empty if
        the manifest has none.

    Raises:
        ValueError: If the manifest is incomplete, or a name is invalid or appears twice.
    """
    manifest = json.loads(path.read_bytes())
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Expected a nonempty JSON object in manifest.json")
    keys: tuple[str, ...] = ("full_train", "full_test")
    if prepared:
        keys += ("full_val",)
    # "seen" collects the names from all groups, so a case that appears twice is found.
    groups: dict[str, list[str]] = {}
    seen: set[str] = set()
    for key in keys:
        names = manifest.get(key)
        if not isinstance(names, list) or not names:
            raise ValueError(f"Expected a nonempty case list in {key}")
        for name in names:
            # Names become file names. Only allow simple characters, so that a name such as
            # "../other" cannot point to a file outside the data folder.
            if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
                raise ValueError(f"Invalid case name in {key}. Use names without paths.")
            if _WINDOWS_DEVICE.match(name):
                raise ValueError(f"Case name {name!r} is reserved on Windows")
            # Windows and many macOS volumes resolve filenames without regard to case.
            if name.casefold() in seen:
                raise ValueError(f"Duplicate case or overlap between splits at {name}")
            seen.add(name.casefold())
        groups[key] = names
    # Raw data and older datasets have no checksums. That is allowed.
    if not prepared or "case_sha256" not in manifest:
        return groups, {}
    # There must be exactly one checksum per case, each with 64 hexadecimal characters.
    hashes = manifest["case_sha256"]
    if (
        not isinstance(hashes, dict)
        or hashes.keys() != {name for names in groups.values() for name in names}
        or not all(isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values())
    ):
        raise ValueError("Expected one SHA-256 checksum per prepared case")
    return groups, hashes


def case_checksum(sample: dict[str, FloatArray]) -> str:
    """Hash fixed-shape arrays in a portable order, independent of ZIP compression.

    "<f4" fixes how the numbers are written as bytes, so every computer gets the same result.

    Args:
        sample: The arrays of one case.

    Returns:
        The checksum as 64 hexadecimal characters.
    """
    digest = hashlib.sha256()
    for key in (*SHAPES, "station_grid", "x_le"):
        digest.update(np.asarray(sample[key], dtype="<f4").tobytes())
    return digest.hexdigest()


def check_archive(path: Path) -> None:
    """Refuse a damaged .npz or .pt file and name it in the error.

    Both are ZIP files, which store a checksum of every part. PyTorch does not compare these
    checksums, so without this check, damaged weights load and give wrong predictions.

    Args:
        path: The file to check.

    Raises:
        ValueError: If the file is incomplete, was changed or is not a ZIP file.
    """
    with path.open("rb") as stream:
        try:
            if ZipFile(stream).testzip() is not None:
                raise BadZipFile("Wrong checksum")
        except Exception as exc:
            # The kind of error depends on where the damage is.
            raise ValueError(f"{path} is damaged or has the wrong format") from exc


def open_archive(path: Path) -> np.lib.npyio.NpzFile:
    """Check an .npz file for damage and open it.

    Use it as ``with open_archive(path) as data:``. Leaving the "with" block closes the file.
    allow_pickle=False refuses files that could run hidden code.

    Args:
        path: The .npz file.

    Returns:
        The open archive.

    Raises:
        ValueError: If the file is damaged or has the wrong format.
    """
    check_archive(path)
    data: np.lib.npyio.NpzFile = np.load(path, allow_pickle=False)
    return data


def real_array(value: object, key: str) -> FloatArray:
    """Reject complex and text arrays before casting can obscure the original data.

    Args:
        value: The array to check.
        key: Its name, used in error messages.

    Returns:
        The array as float32, which is the number format used in the whole project.

    Raises:
        ValueError: If it does not contain normal, finite numbers.
    """
    # The kinds i, u and f are signed integers, unsigned integers and decimal numbers.
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "iuf":
        raise ValueError(f"Expected a real numeric array for {key}")
    # A number that is too large for float32 becomes infinite. Hide NumPy's warning, because the
    # next check catches it anyway.
    with np.errstate(over="ignore"):
        result = np.asarray(value, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"Expected finite float32 values for {key}")
    return result


def read_case(path: Path, *, fields: tuple[str, ...] = tuple(SHAPES)) -> dict[str, FloatArray]:
    """Read one prepared profile, leaving unrequested fields compressed.

    Args:
        path: The .npz file of the case.
        fields: Which arrays to load. The stations (station_grid) and the nose position (x_le) are always
            loaded.

    Returns:
        The arrays by name.

    Raises:
        ValueError: If the file is damaged, or an array is missing, has the wrong shape or is
            physically impossible.
    """
    if not fields or not set(fields).issubset(SHAPES):
        raise ValueError(f"Select one or more fields from {tuple(SHAPES)}")
    with open_archive(path) as archive:
        # Small helper that gives a clear message when an array is missing.
        def read(key: str) -> FloatArray:
            if key not in archive:
                raise ValueError(f"Missing {key} in {path}. Reprocess the case with preprocess.py.")
            return real_array(archive[key], f"{key} in {path}")

        grid = read("station_grid")
        validate_grid(grid)
        nose = read("x_le")
        if nose.ndim != 0:
            raise ValueError(f"Expected one scalar x_le in {path}")
        # The result is not needed here. This call raises an error if the nose position makes no
        # sense together with the grid.
        physical_stations(grid, nose)
        sample = {"station_grid": grid, "x_le": nose}
        for key in fields:
            sample[key] = read(key)
            if sample[key].shape != SHAPES[key]:
                raise ValueError(f"Bad {key} in {path}, expected shape {SHAPES[key]}")

    # The shapes are correct now. The checks below ask if the values are physically possible.
    if "airfoil_y" in sample:
        upper, lower = sample["airfoil_y"]
        # Allow 1e-7 chord of roundoff near the common endpoints.
        if np.any(upper < lower - 1e-7):
            raise ValueError(f"Upper and lower surfaces cross in {path}")
    if "flow_params" in sample:
        sine, cosine, re_scaled = map(float, sample["flow_params"])
        # For any angle, sin² + cos² is 1. If not, these two numbers do not describe an angle.
        if abs(sine**2 + cosine**2 - 1) > 1e-5:
            raise ValueError(f"Expected a unit sine/cosine pair in {path}")
        # Undo the scaling to get the real Reynolds number, which must be above zero.
        if RE_MIN + re_scaled * (RE_MAX - RE_MIN) <= 0:
            raise ValueError(f"Expected a positive Reynolds number in {path}")
    return sample


def read_cases(folder: Path, split: str, *, fields: tuple[str, ...] = tuple(SHAPES)) -> dict[str, FloatArray]:
    """Stack a split. Verify checksums on full reads without opening targets for flow plots.

    Load all cases of one group and join them into big arrays, where the first dimension is the
    case. For example, "cp" becomes [cases, 2, 200].

    Args:
        folder: The folder with the prepared cases.
        split: "train", "val" or "test".
        fields: Which arrays to load.

    Returns:
        The arrays by name, with all cases stacked.

    Raises:
        ValueError: If the split is unknown or a file was changed.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split {split!r}")
    manifest, hashes = read_manifest_with_checksums(folder / "manifest.json", prepared=True)
    # The checksum covers all arrays of a case, so it can only be checked if we load them all.
    verify = bool(hashes) and set(fields) == SHAPES.keys()
    cases = []
    for name in manifest[f"full_{split}"]:
        sample = read_case(folder / f"{name}.npz", fields=fields)
        if verify and case_checksum(sample) != hashes[name]:
            raise ValueError(f"Checksum mismatch for {name}. Restore the original prepared case.")
        cases.append(sample)
    arrays = {key: np.stack([case[key] for case in cases]) for key in (*fields, "x_le")}
    # All cases share the same grid, so keep it once instead of once per case.
    arrays["station_grid"] = cases[0]["station_grid"]
    return arrays
