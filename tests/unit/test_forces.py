"""Check pressure and shear integration against analytic section forces."""

import unittest

import numpy as np

from neurafoil.data.forces import reconstruct_forces
from neurafoil.data.grid import CHEBYSHEV
from neurafoil.data.naca import build_flow_params


class ForceTest(unittest.TestCase):
    # Each test builds shapes for which we can work out the exact forces on paper.
    def setUp(self) -> None:
        # Two sloping sections with a constant vertical thickness of 0.1.
        xi = CHEBYSHEV.astype(np.float64)
        lower = 0.04 * xi
        self.cases: dict[str, np.ndarray] = {
            "station_grid": CHEBYSHEV,
            "x_le": np.array([0, -0.005], dtype=np.float32),
            "flow_params": np.stack([build_flow_params(a, 3e6) for a in (0, 30)]),
            "airfoil_y": np.tile([lower + 0.1, lower], (2, 1, 1)),
            "cp": np.tile([3 - xi, 4 - xi], (2, 1, 1)),
            "cf": np.zeros((2, 2, len(xi))),
        }

    def test_pressure_force_uses_physical_span_and_rotates_into_freestream(self) -> None:
        # Unit pressure difference across the section. The edge connectors
        # contribute +0.1 axially and the sloping surfaces contribute -0.04.
        lift, drag = reconstruct_forces(self.cases)
        sin_alpha, cos_alpha = 0.5, np.sqrt(3) / 2
        np.testing.assert_allclose(lift, [1, 1.005 * cos_alpha - 0.06 * sin_alpha])
        np.testing.assert_allclose(drag, [0.06, 0.06 * cos_alpha + 1.005 * sin_alpha])

    def test_constant_pressure_cancels_and_signed_shear_uses_full_perimeter(self) -> None:
        # The same pressure on all sides pushes equally in every direction, so the total is zero.
        # Constant friction gives a drag of friction times the length of the outline.
        self.cases["cp"].fill(5.0)
        self.cases["cf"].fill(-0.02)
        lift, drag = reconstruct_forces(self.cases)
        perimeter = 2 * np.hypot([1, 1.005], 0.04) + 2 * 0.1
        np.testing.assert_allclose(lift, 0, atol=1e-12)
        np.testing.assert_allclose(drag, -0.02 * perimeter)

    def test_reflection_reverses_lift_and_preserves_drag(self) -> None:
        # Flip the airfoil and the flow upside down. Lift must change sign and drag must stay the
        # same.
        self.cases["cf"][:, 0] = 0.01
        lift, drag = reconstruct_forces(self.cases)
        self.cases["flow_params"][:, 0] *= -1
        self.cases["airfoil_y"] = -self.cases["airfoil_y"][:, ::-1]
        for field in ("cp", "cf"):
            self.cases[field] = self.cases[field][:, ::-1]
        mirrored_lift, mirrored_drag = reconstruct_forces(self.cases)
        np.testing.assert_allclose(mirrored_lift, -lift)
        np.testing.assert_allclose(mirrored_drag, drag)

    def test_rejects_mismatched_cases_and_nonfinite_fields(self) -> None:
        # Cut each input to the wrong length, one at a time. The error must name the bad input.
        for field in ("station_grid", "flow_params", "x_le", "cp"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                reconstruct_forces({**self.cases, field: self.cases[field][:1]})
        self.cases["cf"][0, 0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "cf"):
            reconstruct_forces(self.cases)
