"""Validate the manifest and load prepared NumPy arrays without importing PyTorch."""

import hashlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .grid import N_STATIONS, FloatArray, grid_name, physical_stations
from .naca import RE_MAX, RE_MIN

# These names remain reserved on Windows even when followed by an extension.
_WINDOWS_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)", re.IGNORECASE)

SHAPES = {
    "airfoil_y": (2, N_STATIONS),
    "flow_params": (3,),
    "cp": (2, N_STATIONS),
    "cf": (2, N_STATIONS),
    "coeffs": (2,),
}


def read_manifest(path: Path, *, prepared: bool) -> dict[str, list[str]]:
    """Validate disjoint AirfRANS splits, including validation cases for prepared data."""
    groups, _ = read_manifest_with_checksums(path, prepared=prepared)
    return groups


def read_manifest_with_checksums(
    path: Path, *, prepared: bool
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Read case lists and, for newly prepared data, their expected content hashes."""
    manifest = json.loads(path.read_bytes())
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Expected a nonempty JSON object in manifest.json")
    keys: tuple[str, ...] = ("full_train", "full_test")
    if prepared:
        keys += ("full_val",)
    groups: dict[str, list[str]] = {}
    seen: set[str] = set()
    for key in keys:
        names = manifest.get(key)
        if not isinstance(names, list) or not names:
            raise ValueError(f"Expected a nonempty case list in {key}")
        for name in names:
            if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
                raise ValueError(f"Invalid case name in {key}. Use names without paths.")
            if _WINDOWS_DEVICE.match(name):
                raise ValueError(f"Case name {name!r} is reserved on Windows")
            # Windows and many macOS volumes resolve filenames without regard to case.
            if name.casefold() in seen:
                raise ValueError(f"Duplicate case or overlap between splits at {name}")
            seen.add(name.casefold())
        groups[key] = names
    if not prepared or "case_sha256" not in manifest:
        return groups, {}
    hashes = manifest["case_sha256"]
    if (
        not isinstance(hashes, dict)
        or hashes.keys() != {name for names in groups.values() for name in names}
        or not all(isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values())
    ):
        raise ValueError("Expected one SHA-256 checksum per prepared case")
    return groups, hashes


def case_checksum(sample: dict[str, FloatArray]) -> str:
    """Hash fixed-shape arrays in a portable order, independent of ZIP compression."""
    digest = hashlib.sha256()
    for key in (*SHAPES, "cp_x", "x_le"):
        digest.update(np.asarray(sample[key], dtype="<f4").tobytes())
    return digest.hexdigest()


@contextmanager
def open_archive(path: Path) -> Iterator[np.lib.npyio.NpzFile]:
    """Close the file even when NumPy fails while parsing a damaged ZIP header."""
    with path.open("rb") as stream:
        data = np.load(stream, allow_pickle=False)
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise TypeError(f"{path} must be an NPZ archive")
        with data:
            yield data


def real_array(value: object, key: str) -> FloatArray:
    """Reject complex and text arrays before casting can obscure the original data."""
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "iuf":
        raise ValueError(f"Expected a real numeric array for {key}")
    with np.errstate(over="ignore"):
        result = np.asarray(value, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"Expected finite float32 values for {key}")
    return result


def read_case(path: Path, *, fields: tuple[str, ...] = tuple(SHAPES)) -> dict[str, FloatArray]:
    """Read one prepared profile, leaving unrequested fields compressed."""
    if not fields or not set(fields).issubset(SHAPES):
        raise ValueError(f"Select one or more fields from {tuple(SHAPES)}")
    with open_archive(path) as archive:

        def read(key: str) -> FloatArray:
            if key not in archive:
                raise ValueError(f"Missing {key} in {path}. Reprocess the case with preprocess.py.")
            return real_array(archive[key], f"{key} in {path}")

        grid = read("cp_x")
        grid_name(grid)
        nose = read("x_le")
        if nose.ndim != 0:
            raise ValueError(f"Expected one scalar x_le in {path}")
        physical_stations(grid, nose)
        sample = {"cp_x": grid, "x_le": nose}
        for key in fields:
            sample[key] = read(key)
            if sample[key].shape != SHAPES[key]:
                raise ValueError(f"Bad {key} in {path}, expected shape {SHAPES[key]}")

    if "airfoil_y" in sample:
        upper, lower = sample["airfoil_y"]
        # Allow 1e-7 chord of roundoff near the common endpoints.
        if np.any(upper < lower - 1e-7):
            raise ValueError(f"Upper and lower surfaces cross in {path}")
    if "flow_params" in sample:
        sine, cosine, re_scaled = map(float, sample["flow_params"])
        if abs(sine**2 + cosine**2 - 1) > 1e-5:
            raise ValueError(f"Expected a unit sine/cosine pair in {path}")
        if RE_MIN + re_scaled * (RE_MAX - RE_MIN) <= 0:
            raise ValueError(f"Expected a positive Reynolds number in {path}")
    return sample


def read_cases(folder: Path, split: str, *, fields: tuple[str, ...] = tuple(SHAPES)) -> dict[str, FloatArray]:
    """Stack a split. Verify checksums on full reads without opening targets for flow plots."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split {split!r}")
    manifest, hashes = read_manifest_with_checksums(folder / "manifest.json", prepared=True)
    verify = bool(hashes) and set(fields) == SHAPES.keys()
    cases = []
    for name in manifest[f"full_{split}"]:
        sample = read_case(folder / f"{name}.npz", fields=fields)
        if verify and case_checksum(sample) != hashes[name]:
            raise ValueError(f"Checksum mismatch for {name}. Restore the original prepared case.")
        cases.append(sample)
    arrays = {key: np.stack([case[key] for case in cases]) for key in (*fields, "x_le")}
    arrays["cp_x"] = cases[0]["cp_x"]
    return arrays
