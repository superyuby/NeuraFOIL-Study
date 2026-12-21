"""Read the ASCII, unit-span OpenFOAM cases distributed with AirfRANS.

Only the aerofoil patch, owner-cell pressure and matching force row are needed.
The reader deliberately targets this dataset's extruded, quadrilateral wall faces.
"""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .grid import FloatArray


@dataclass(frozen=True)
class WallFields:
    """Face-centred kinematic pressure and wall shear, plus integrated Cl and Cd."""

    centers: FloatArray
    area_vectors: FloatArray
    pressure: FloatArray
    shear: FloatArray
    cl: float
    cd: float


def _read(path: Path) -> bytes:
    """Read ASCII or gzip input and discard inactive dictionary declarations."""
    if path.is_file():
        content = path.read_bytes()
    else:
        with gzip.open(path.with_name(path.name + ".gz"), "rb") as stream:
            content = stream.read()
    return re.sub(rb"//[^\r\n]*|/\*.*?\*/", b" ", content, flags=re.DOTALL)


def _patch(content: bytes) -> bytes:
    patches = list(re.finditer(rb"(?<![\w.-])aerofoil\s*\{([^{}]*)\}", content))
    if len(patches) != 1:
        raise ValueError("Expected exactly one aerofoil boundary patch")
    return patches[0][1]


def _integer(content: bytes, key: bytes) -> int:
    match = re.search(rb"\b" + key + rb"\s+(\d+)\s*;", content)
    if match is None:
        raise ValueError(f"Missing patch entry {key.decode()}")
    return int(match[1])


def _list(content: bytes) -> tuple[int, bytes]:
    """Isolate a counted ASCII list without tokenizing unrelated field data."""
    match = re.search(rb"(?m)^[ \t]*(\d+)\s*\(\s*\n", content)
    if match is None:
        raise ValueError("Expected a counted OpenFOAM ASCII list")
    end = re.compile(rb"(?m)^[ \t]*\)").search(content, match.end())
    if end is None:
        raise ValueError("Unterminated OpenFOAM ASCII list")
    return int(match[1]), content[match.end() : end.start()]


def _vectors(content: bytes) -> NDArray[np.float64]:
    size, body = _list(content)
    return np.fromstring(body.translate(None, b"()"), sep=" ").reshape(size, 3)


def _wall_geometry(mesh: Path, start: int, count: int) -> tuple[FloatArray, FloatArray]:
    """Use oriented patch faces so the result is independent of mesh numbering."""
    size, faces = _list(_read(mesh / "faces"))
    if start < 0 or count < 1 or start + count > size:
        raise ValueError("Invalid aerofoil face range")
    # Only decode the wall connectivity. Other faces may have different vertex counts.
    rows = faces.splitlines()
    if len(rows) != size:
        # A comment on its own line must not change the mesh face numbering.
        rows = [row for row in rows if row.strip()]
        if len(rows) != size:
            raise ValueError("Unexpected number of OpenFOAM faces")
    rows = rows[start : start + count]
    data = b" ".join(rows).replace(b"(", b" ").replace(b")", b" ")
    indices = np.fromstring(data, dtype=np.int64, sep=" ").reshape(count, 5)
    if (indices[:, 0] != 4).any() or (indices[:, 1:] < 0).any():
        raise ValueError("Expected extruded quadrilateral wall faces")
    points = _vectors(_read(mesh / "points"))
    corners = points[indices[:, 1:]]
    area = 0.5 * np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    return corners.mean(axis=1).astype(np.float32), area.astype(np.float32)


def _kinematic_field(path: Path) -> bytes:
    content = _read(path)
    if not re.search(rb"\bdimensions\s*\[\s*0\s+2\s+-2\s+0\s+0\s+0\s+0\s*\]", content):
        raise ValueError(f"{path.name} must use kinematic units")
    return content


def _pressure(mesh: Path, field: bytes, start: int, count: int) -> FloatArray:
    """For the SST zero-gradient wall, the pressure equals the adjacent cell value."""
    patch = _patch(field)
    if not re.search(rb"\btype\s+zeroGradient\s*;", patch):
        raise ValueError("Expected zeroGradient pressure on the aerofoil")
    size, body = _list(_read(mesh / "owner"))
    owners = np.fromstring(body, dtype=np.int64, sep=" ").reshape(size)[start : start + count]
    if len(owners) != count or np.any(owners < 0):
        raise ValueError("Invalid owner cells for the aerofoil patch")
    # Other patches can carry counted lists even when the cell field is uniform.
    internal = field.partition(b"boundaryField")[0]
    uniform = re.search(rb"\binternalField\s+uniform\s+([^\s;]+)\s*;", internal)
    if uniform is not None:
        return np.full(count, float(uniform[1]), dtype=np.float32)
    values = re.search(rb"\binternalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(([^()]*)\)\s*;", internal)
    if values is None:
        raise ValueError("Expected a uniform or nonuniform scalar pressure internalField")
    cells = int(values[1])
    if np.any(owners >= cells):
        raise ValueError("Invalid owner cells for the aerofoil patch")
    return np.fromstring(values[2], dtype=np.float32, sep=" ").reshape(cells)[owners]


def _wall_shear(field: bytes, count: int) -> FloatArray:
    """Read the aerofoil value entry, ignoring vector lists under other keys."""
    *entries, tail = _patch(field).split(b";")
    values = [entry.strip() for entry in entries if re.match(rb"\s*value(?:\s|$)", entry)]
    if len(values) != 1 or tail.strip():
        raise ValueError("Expected exactly one terminated wallShearStress value")

    uniform = re.fullmatch(rb"value\s+uniform\s*(\(.*\))", values[0], re.DOTALL)
    counted = re.fullmatch(rb"value\s+nonuniform\s+List<vector>\s*(\d+)\s*\((.*)\)", values[0], re.DOTALL)
    if uniform:
        size, body = 1, uniform[1]
    elif counted:
        size, body = int(counted[1]), counted[2]
        if size != count:
            raise ValueError("Shear and wall face counts differ")
    else:
        raise ValueError("Expected a uniform vector or nonuniform List<vector> for wallShearStress")

    # Check each triple separately so missing and extra components cannot cancel.
    vector = re.compile(rb"\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)")
    rows = vector.findall(body)
    if len(rows) != size or vector.sub(b"", body).strip():
        raise ValueError("Malformed wallShearStress vectors")
    shear = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(shear).all():
        raise ValueError("Non-finite wallShearStress vectors")
    return np.repeat(shear, count, axis=0) if uniform else shear


def _coefficients(path: Path, time: int) -> tuple[float, float]:
    """Select Cl and Cd by name from the final row of the matching force record."""
    columns: list[bytes] = []
    last = b""
    with path.open("rb") as stream:
        for line in stream:
            line = line.strip()
            if line.startswith(b"#"):
                names = line[1:].split()
                if names and names[0] == b"Time":
                    columns = names
                    last = b""
            elif line:
                last = line
    if any(columns.count(key) != 1 for key in (b"Time", b"Cl", b"Cd")):
        raise ValueError("Expected a force coefficient header with unique Time, Cl and Cd columns")
    row = last.split()
    if len(row) != len(columns):
        raise ValueError("Final force coefficient row does not match its header")
    if float(row[0]) != time:
        raise ValueError(f"Force coefficients do not match time {time}")
    return float(row[columns.index(b"Cl")]), float(row[columns.index(b"Cd")])


def read_openfoam(case: Path) -> WallFields:
    """Extract native wall fields from one AirfRANS OF_dataset case directory."""
    mesh = case / "constant" / "polyMesh"
    patch = _patch(_read(mesh / "boundary"))
    start = _integer(patch, b"startFace")
    count = _integer(patch, b"nFaces")
    times = [int(p.name) for p in case.iterdir() if p.name.isdigit() and p.is_dir()]
    if not times or max(times) <= 0:
        raise ValueError("Missing final OpenFOAM solution")
    time = max(times)
    solution = case / str(time)
    shear = _wall_shear(_kinematic_field(solution / "wallShearStress"), count)
    cl, cd = _coefficients(case / "postProcessing/forceCoeffs1/0/coefficient.dat", time)
    pressure = _pressure(mesh, _kinematic_field(solution / "p"), start, count)
    centers, areas = _wall_geometry(mesh, start, count)
    return WallFields(centers, areas, pressure, shear, cl, cd)
