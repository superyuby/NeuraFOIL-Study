"""Optional reader for NeuraFOIL's extracted, unresampled OpenFOAM wall fields."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, PositiveInt

from .io import open_archive, real_array
from .openfoam import WallFields


class ForceCoefficients(BaseModel):
    """Match the Cl and Cd keys in the OpenFOAM force record."""

    time: PositiveInt
    lift: FiniteFloat = Field(alias="Cl")
    drag: FiniteFloat = Field(alias="Cd")


class WallMetadata(BaseModel):
    """Check that the cache uses the same patch and kinematic units as the raw reader."""

    case_name: str
    time: PositiveInt
    coefficients: ForceCoefficients
    patch: Literal["aerofoil"]
    p_ref: FiniteFloat
    pressure_dimensions: Literal["[0 2 -2 0 0 0 0]"]
    wall_shear_stress_dimensions: Literal["[0 2 -2 0 0 0 0]"]


def read_cached_wall(path: Path) -> WallFields:
    """Reject stale force rows or mislabeled cases before sampling the wall."""
    with open_archive(path) as archive:
        raw = archive["metadata"]
        if raw.ndim != 0 or raw.dtype.kind not in ("S", "U"):
            raise ValueError("Expected a scalar JSON string in cached metadata")
        metadata = WallMetadata.model_validate_json(raw.item())
        forces = metadata.coefficients
        if metadata.case_name != path.stem or metadata.time != forces.time:
            raise ValueError("Cached case name or force time mismatch")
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
