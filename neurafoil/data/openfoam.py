"""Read the ASCII, unit-span OpenFOAM cases distributed with AirfRANS.

OpenFOAM is the program that ran the airflow simulations. It splits the air around the airfoil
into many small cells. Each cell has flat sides called faces. The faces that touch the airfoil are
the "wall faces", and they are the only ones we need.

What a case folder contains, and what we take from it:

- constant/polyMesh/points: the corner points of all faces.
- constant/polyMesh/faces: which points form each face.
- constant/polyMesh/owner: which cell each face belongs to.
- constant/polyMesh/boundary: which faces form the airfoil (the "aerofoil" patch).
- <time>/p and <time>/wallShearStress: pressure and friction at the end of the simulation.
- postProcessing/.../coefficient.dat: total lift and drag.

Only the aerofoil patch, owner-cell pressure and matching force row are needed. The reader
deliberately targets this dataset's extruded, quadrilateral wall faces. "Extruded" means that the
2D airfoil was stretched sideways into a thin 3D slice, so each wall face has four corners.

The files are read as bytes (b"...") instead of text because that is faster for large files. Many
functions search with regular expressions (re), which are patterns that describe the text to look
for.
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
    """Face-centred kinematic pressure and wall shear, plus integrated Cl and Cd.

    Everything we need from one simulation. "Kinematic" means divided by the air density, which is
    how OpenFOAM stores values for air at low speed.

    Attributes:
        centers: Middle point of each wall face, [faces, 3] with x, y and z.
        area_vectors: One arrow per face, [faces, 3]. Its direction is perpendicular to the face
            and its length is the area.
        pressure: One pressure value per face, [faces].
        shear: Friction on each face as an arrow, [faces, 3].
        cl: Total lift, computed by OpenFOAM itself.
        cd: Total drag, computed by OpenFOAM itself.
    """

    centers: FloatArray
    area_vectors: FloatArray
    pressure: FloatArray
    shear: FloatArray
    cl: float
    cd: float


def _read(path: Path) -> bytes:
    """Read ASCII or gzip input and discard inactive dictionary declarations.

    Some files are compressed and end in .gz. Try the plain name first and then the compressed
    one. Comments (// ... and /* ... */) are removed so that switched-off settings are never read
    by mistake.

    Args:
        path: The file name without .gz.

    Returns:
        The content without comments.
    """
    if path.is_file():
        content = path.read_bytes()
    else:
        with gzip.open(path.with_name(path.name + ".gz"), "rb") as stream:
            content = stream.read()
    return re.sub(rb"//[^\r\n]*|/\*.*?\*/", b" ", content, flags=re.DOTALL)


def _patch(content: bytes) -> bytes:
    """Find the text between the braces of ``aerofoil { ... }``.

    The start of the pattern makes sure that we do not match a longer name such as
    "other-aerofoil".

    Args:
        content: The text of an OpenFOAM file.

    Returns:
        The settings of the airfoil patch.

    Raises:
        ValueError: If there is no such patch, or more than one.
    """
    patches = list(re.finditer(rb"(?<![\w.-])aerofoil\s*\{([^{}]*)\}", content))
    if len(patches) != 1:
        raise ValueError("Expected exactly one aerofoil boundary patch")
    return patches[0][1]


def _integer(content: bytes, key: bytes) -> int:
    """Read a whole number from an entry such as ``nFaces 4;``.

    Args:
        content: The text to search.
        key: The name of the entry.

    Returns:
        The number.

    Raises:
        ValueError: If the entry is missing.
    """
    match = re.search(rb"\b" + key + rb"\s+(\d+)\s*;", content)
    if match is None:
        raise ValueError(f"Missing patch entry {key.decode()}")
    return int(match[1])


def _list(content: bytes) -> tuple[int, bytes]:
    """Isolate a counted ASCII list without tokenizing unrelated field data.

    OpenFOAM writes a list as its length, then "(", then the items, then ")".

    Args:
        content: The text to search.

    Returns:
        The length and the raw text of the items.

    Raises:
        ValueError: If there is no complete list.
    """
    match = re.search(rb"(?m)^[ \t]*(\d+)\s*\(\s*\n", content)
    if match is None:
        raise ValueError("Expected a counted OpenFOAM ASCII list")
    end = re.compile(rb"(?m)^[ \t]*\)").search(content, match.end())
    if end is None:
        raise ValueError("Unterminated OpenFOAM ASCII list")
    return int(match[1]), content[match.end() : end.start()]


def _vectors(content: bytes) -> NDArray[np.float64]:
    """Read a list of points such as (0 0.1 0).

    Args:
        content: The text with the list.

    Returns:
        An array of shape [size, 3].
    """
    size, body = _list(content)
    # Remove all brackets, read one long row of numbers, then cut it into groups of three.
    return np.fromstring(body.translate(None, b"()"), sep=" ").reshape(size, 3)


def _wall_geometry(mesh: Path, start: int, count: int) -> tuple[FloatArray, FloatArray]:
    """Use oriented patch faces so the result is independent of mesh numbering.

    The faces of the airfoil are stored one after another, so "start" and "count" are enough to
    find them.

    Args:
        mesh: The polyMesh folder.
        start: Number of the first airfoil face.
        count: Number of airfoil faces.

    Returns:
        The center point and the area arrow of each wall face, both [faces, 3].

    Raises:
        ValueError: If the faces cannot be found or do not have four corners.
    """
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
    # Keep only the lines that belong to the airfoil.
    rows = rows[start : start + count]
    # A face looks like "4(0 1 2 3)": four corners, followed by the numbers of its points. Without
    # brackets this becomes five numbers per face.
    data = b" ".join(rows).replace(b"(", b" ").replace(b")", b" ")
    indices = np.fromstring(data, dtype=np.int64, sep=" ").reshape(count, 5)
    if (indices[:, 0] != 4).any() or (indices[:, 1:] < 0).any():
        raise ValueError("Expected extruded quadrilateral wall faces")
    points = _vectors(_read(mesh / "points"))
    # Look up the coordinates of the four corners: [faces, 4 corners, 3 coordinates].
    corners = points[indices[:, 1:]]
    # The cross product of the two diagonals is perpendicular to the face, and half its length is
    # the area. The order of the corners decides which way the arrow points.
    area = 0.5 * np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    # The center is the average of the four corners.
    return corners.mean(axis=1).astype(np.float32), area.astype(np.float32)


def _kinematic_field(path: Path) -> bytes:
    """Read a field file and check its units.

    The seven numbers are powers of kg, m, s and four more basic units. [0 2 -2 0 0 0 0] means
    m²/s², which is pressure divided by density.

    Args:
        path: The field file.

    Returns:
        The content of the file.

    Raises:
        ValueError: If the units are different.
    """
    content = _read(path)
    if not re.search(rb"\bdimensions\s*\[\s*0\s+2\s+-2\s+0\s+0\s+0\s+0\s*\]", content):
        raise ValueError(f"{path.name} must use kinematic units")
    return content


def _pressure(mesh: Path, field: bytes, start: int, count: int) -> FloatArray:
    """For the SST zero-gradient wall, the pressure equals the adjacent cell value.

    The simulation stores pressure inside the cells and not on the wall. "zeroGradient" means that
    the pressure does not change between the wall and the cell next to it. So for each wall face,
    find the cell it belongs to (its owner) and use that cell's pressure. SST is the name of the
    turbulence model used in these simulations.

    Args:
        mesh: The polyMesh folder.
        field: The content of the pressure file.
        start: Number of the first airfoil face.
        count: Number of airfoil faces.

    Returns:
        One pressure value per wall face.

    Raises:
        ValueError: If the file does not have the expected form.
    """
    patch = _patch(field)
    if not re.search(rb"\btype\s+zeroGradient\s*;", patch):
        raise ValueError("Expected zeroGradient pressure on the aerofoil")
    # The owner file has one cell number per face. Keep only the airfoil faces.
    size, body = _list(_read(mesh / "owner"))
    owners = np.fromstring(body, dtype=np.int64, sep=" ").reshape(size)[start : start + count]
    if len(owners) != count or np.any(owners < 0):
        raise ValueError("Invalid owner cells for the aerofoil patch")
    # Other patches can carry counted lists even when the cell field is uniform.
    internal = field.partition(b"boundaryField")[0]
    # There are two ways to store the field. "uniform" is one value for all cells.
    uniform = re.search(rb"\binternalField\s+uniform\s+([^\s;]+)\s*;", internal)
    if uniform is not None:
        return np.full(count, float(uniform[1]), dtype=np.float32)
    # "nonuniform" is a list with one value per cell.
    values = re.search(rb"\binternalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(([^()]*)\)\s*;", internal)
    if values is None:
        raise ValueError("Expected a uniform or nonuniform scalar pressure internalField")
    cells = int(values[1])
    if np.any(owners >= cells):
        raise ValueError("Invalid owner cells for the aerofoil patch")
    # [owners] picks the pressure of the owner cell for each wall face.
    return np.fromstring(values[2], dtype=np.float32, sep=" ").reshape(cells)[owners]


def _wall_shear(field: bytes, count: int) -> FloatArray:
    """Read the aerofoil value entry, ignoring vector lists under other keys.

    Wall shear is the rubbing force of the air along the surface, per unit of area.

    Args:
        field: The content of the wallShearStress file.
        count: Number of airfoil faces.

    Returns:
        One arrow per wall face, [faces, 3].

    Raises:
        ValueError: If the values are missing, incomplete or not finite.
    """
    # Each setting ends with ";". Split the patch there and keep the one called "value". The part
    # after the last ";" goes into "tail" and must be empty.
    *entries, tail = _patch(field).split(b";")
    values = [entry.strip() for entry in entries if re.match(rb"\s*value(?:\s|$)", entry)]
    if len(values) != 1 or tail.strip():
        raise ValueError("Expected exactly one terminated wallShearStress value")

    # Again two forms: one arrow for all faces, or a list with one arrow per face.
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
    # If there was a single arrow for all faces, repeat it for each face.
    return np.repeat(shear, count, axis=0) if uniform else shear


def _coefficients(path: Path, time: int) -> tuple[float, float]:
    """Select Cl and Cd by name from the final row of the matching force record.

    The file is a table with one row per time step. We want the last row, because the simulation
    has settled by then. Columns are found by name because their order can differ between files.

    Args:
        path: The coefficient.dat file.
        time: The time step we expect in the last row.

    Returns:
        Lift and drag.

    Raises:
        ValueError: If the columns or the time step do not match.
    """
    columns: list[bytes] = []
    last = b""
    with path.open("rb") as stream:
        for line in stream:
            line = line.strip()
            # Lines that start with # are headers. The one that starts with "Time" names the
            # columns.
            if line.startswith(b"#"):
                names = line[1:].split()
                if names and names[0] == b"Time":
                    columns = names
                    last = b""
            elif line:
                # Keep overwriting, so that the last row of the file is what remains.
                last = line
    if any(columns.count(key) != 1 for key in (b"Time", b"Cl", b"Cd")):
        raise ValueError("Expected a force coefficient header with unique Time, Cl and Cd columns")
    row = last.split()
    if len(row) != len(columns):
        raise ValueError("Final force coefficient row does not match its header")
    # The forces must come from the same moment as the pressure and friction we read.
    if float(row[0]) != time:
        raise ValueError(f"Force coefficients do not match time {time}")
    return float(row[columns.index(b"Cl")]), float(row[columns.index(b"Cd")])


def read_openfoam(case: Path) -> WallFields:
    """Extract native wall fields from one AirfRANS OF_dataset case directory.

    "Native" means the original points of the simulation, before we move them to our 200 stations.

    Args:
        case: The folder of one simulation.

    Returns:
        The wall fields and total forces at the final time step.

    Raises:
        ValueError: If the case is incomplete or has an unexpected format.
    """
    mesh = case / "constant" / "polyMesh"
    # Find out which faces belong to the airfoil.
    patch = _patch(_read(mesh / "boundary"))
    start = _integer(patch, b"startFace")
    count = _integer(patch, b"nFaces")
    # Results are stored in folders named after the time step, such as 20000. The largest number
    # is the final result.
    times = [int(p.name) for p in case.iterdir() if p.name.isdigit() and p.is_dir()]
    if not times or max(times) <= 0:
        raise ValueError("Missing final OpenFOAM solution")
    time = max(times)
    solution = case / str(time)
    # Now read each piece with the helpers above.
    shear = _wall_shear(_kinematic_field(solution / "wallShearStress"), count)
    cl, cd = _coefficients(case / "postProcessing/forceCoeffs1/0/coefficient.dat", time)
    pressure = _pressure(mesh, _kinematic_field(solution / "p"), start, count)
    centers, areas = _wall_geometry(mesh, start, count)
    return WallFields(centers, areas, pressure, shear, cl, cd)
