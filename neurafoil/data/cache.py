"""Optional reader for NeuraFOIL's extracted, unresampled OpenFOAM wall fields.

Reading the raw OpenFOAM files is slow. If the wall values were already extracted to one small
file per case, this reader loads those instead. It returns the same WallFields object as
openfoam.py, so the rest of the code does not notice the difference.

Pydantic is a library that checks data. You describe the fields and types you expect, and it
raises an error when the data does not fit.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, PositiveInt

from .io import open_archive, real_array
from .openfoam import WallFields


class ForceCoefficients(BaseModel):
    """Match the Cl and Cd keys in the OpenFOAM force record.

    An alias is the name used in the file. Our own code uses the clearer names lift and drag.

    Attributes:
        time: The time step of the forces.
        lift: Total lift, called Cl in the file.
        drag: Total drag, called Cd in the file.
    """

    time: PositiveInt
    lift: FiniteFloat = Field(alias="Cl")
    drag: FiniteFloat = Field(alias="Cd")


class WallMetadata(BaseModel):
    """Check that the cache uses the same patch and kinematic units as the raw reader.

    Metadata is information about the data, such as its units. Literal means that only this exact
    text is accepted.

    Attributes:
        case_name: Name of the simulation.
        time: The time step of the fields.
        coefficients: Lift and drag.
        patch: Must be the airfoil surface.
        p_ref: The reference pressure.
        pressure_dimensions: Units of the pressure, m²/s².
        wall_shear_stress_dimensions: Units of the friction, m²/s².
    """

    case_name: str
    time: PositiveInt
    coefficients: ForceCoefficients
    patch: Literal["aerofoil"]
    p_ref: FiniteFloat
    pressure_dimensions: Literal["[0 2 -2 0 0 0 0]"]
    wall_shear_stress_dimensions: Literal["[0 2 -2 0 0 0 0]"]


def read_cached_wall(path: Path) -> WallFields:
    """Reject stale force rows or mislabeled cases before sampling the wall.

    Args:
        path: The .npz file of one case.

    Returns:
        The same object that read_openfoam gives.

    Raises:
        ValueError: If the metadata does not match the case.
    """
    with open_archive(path) as archive:
        # The metadata is stored as a single piece of JSON text inside the archive. Zero
        # dimensions means "one value". The kinds S and U are the two text types in NumPy.
        raw = archive["metadata"]
        if raw.ndim != 0 or raw.dtype.kind not in ("S", "U"):
            raise ValueError("Expected a scalar JSON string in cached metadata")
        metadata = WallMetadata.model_validate_json(raw.item())
        forces = metadata.coefficients
        # path.stem is the file name without its extension. The file must hold the case that its
        # name promises, and the forces must be from the same time step as the fields.
        if metadata.case_name != path.stem or metadata.time != forces.time:
            raise ValueError("Cached case name or force time mismatch")
        # All pressures are measured relative to zero. Another reference would shift every Cp.
        if metadata.p_ref != 0:
            raise ValueError("Expected zero reference pressure")
        return WallFields(
            real_array(archive["face_centers"], "face_centers"),
            real_array(archive["face_area_vectors"], "face_area_vectors"),
            real_array(archive["pressure"], "pressure"),
            real_array(archive["wall_shear_stress"], "wall_shear_stress"),
            forces.lift,
            forces.drag,
        )
