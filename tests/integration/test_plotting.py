"""Exercise the plotting CLI without a display, checkpoints or external CFD files."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from neurafoil.cli.plot import main
from neurafoil.data.grid import CHEBYSHEV, UNIFORM, physical_stations
from neurafoil.data.naca import build_flow_params, generate_naca_sample
from tests.fixtures import write_training_cases


@unittest.skipUnless(find_spec("matplotlib"), "requires the plot extra")
@patch.dict(os.environ, MPLBACKEND="Agg")
class PlottingTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.figures = self.root / "study figures"

    def test_sampling_preserves_leading_zeroes_in_naca_code(self) -> None:
        # An SVG image is a text file, so we can search for words in it.
        output = self.figures / "chord spacing.svg"
        main(["sampling", "--naca", "0012", "--out", str(output)])
        svg = output.read_text(encoding="utf-8")
        self.assertIn("0012", svg)
        self.assertIn("chebyshev", svg.lower())
        self.assertIn("29 stations", svg)
        self.assertIn("10 stations", svg)

    def test_dataset_needs_no_held_out_targets(self) -> None:
        # The test case only has flow conditions here. The plot must work without its results.
        # Every PNG file starts with the bytes checked in the last line.
        write_training_cases(self.root)
        np.savez(
            self.root / "held_out.npz",
            station_grid=CHEBYSHEV,
            x_le=0.0,
            flow_params=build_flow_params(14, 3e6),
        )
        output = self.figures / "flow conditions.png"
        main(["dataset", "--data", str(self.root), "--out", str(output)])
        self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_corrupt_archive_fails_without_publishing_a_figure(self) -> None:
        # Replace a case with a broken zip file. No half-finished figure may be left behind.
        write_training_cases(self.root)
        (self.root / "a.npz").write_bytes(b"PK\x03\x04broken")
        output = self.figures / "broken.png"
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
            main(["dataset", "--data", str(self.root), "--out", str(output)])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("a.npz is damaged", errors.getvalue())
        self.assertFalse(output.exists())

    def test_dataset_rejects_different_grids_across_splits(self) -> None:
        write_training_cases(self.root)
        np.savez(self.root / "held_out.npz", station_grid=UNIFORM, flow_params=build_flow_params(14, 3e6))
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            main(["dataset", "--data", str(self.root), "--out", str(self.figures / "mixed.png")])
        self.assertIn("Chebyshev grid", errors.getvalue())

    def test_invalid_naca_code_writes_no_figure(self) -> None:
        output = self.figures / "invalid.png"
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
            main(["sampling", "--naca", "invalid", "--out", str(output)])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("NACA", errors.getvalue())
        self.assertFalse(output.exists())

    def test_renderer_cannot_replace_an_existing_figure(self) -> None:
        # Call the drawing function directly, to test the protection inside it as well.
        from neurafoil.plotting import plot_sampling

        output = self.root / "protected.svg"
        output.write_bytes(b"existing figure")
        with self.assertRaises(FileExistsError):
            plot_sampling(output)
        self.assertEqual(output.read_bytes(), b"existing figure")

    def test_prediction_plots_only_surface_fields_for_cnn(self) -> None:
        # The CNN has no attention map, so the figure must not mention one.
        from neurafoil.plotting import plot_prediction

        sample = generate_naca_sample("2412", CHEBYSHEV, 5, 3e6)
        y = sample["airfoil_y"]
        fields = {"coeffs": np.array([0.75, 0.01]), "cp": -y, "cf": y / 100}
        output = self.figures / "cnn.svg"
        plot_prediction("Example", sample, {"cnn": fields}, output)
        svg = output.read_text(encoding="utf-8")
        self.assertIn("Pressure coefficient", svg)
        self.assertIn("Drag-direction wall shear", svg)
        self.assertNotIn("self-attention", svg)

    def test_one_high_weight_does_not_darken_the_attention_map(self) -> None:
        from matplotlib.figure import Figure

        from neurafoil import plotting

        maps = np.full((4, len(CHEBYSHEV), len(CHEBYSHEV)), 0.005)
        maps[:, 0, 0] = 1
        ax = Figure().add_subplot()
        plotting._attention_map(ax, CHEBYSHEV, maps)
        self.assertEqual(ax.collections[0].get_clim(), (0, 0.005))

        # A diagonal map has fewer than 2% nonzero cells.
        ax = Figure().add_subplot()
        plotting._attention_map(ax, CHEBYSHEV, np.eye(len(CHEBYSHEV))[None])
        self.assertEqual(ax.collections[0].get_clim(), (0, 1))

    def test_prediction_heatmap_preserves_targets_and_sources(self) -> None:
        # Draw a known attention map and check that its rows and columns were not swapped.
        from neurafoil import plotting

        sample = generate_naca_sample("2412", CHEBYSHEV, 5, 3e6)
        x = physical_stations(CHEBYSHEV, sample["x_le"])
        y = sample["airfoil_y"]
        fields = {"coeffs": np.array([0.75, 0.01]), "cp": -y, "cf": y / 100}
        # Asymmetric weights make an accidental transpose observable.
        maps = np.zeros((4, len(x), len(x)))
        for head in range(4):
            maps[head, :, 30 + head] = 1
        results = {"cnn": fields, "self_attention": {**fields, "weights": maps}}
        output = self.figures / "attention.png"
        with patch.object(plotting, "_save", wraps=plotting._save) as save:
            plotting.plot_prediction("Example", sample, results, output)
        self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        figure = save.call_args.args[0]
        heatmap = next(ax for ax in figure.axes if "Source station" in ax.get_xlabel())
        self.assertIn("Target station", heatmap.get_ylabel())
        np.testing.assert_allclose(heatmap.get_xlim(), x[[0, -1]])
        np.testing.assert_allclose(heatmap.get_ylim(), x[[0, -1]])
        mesh = heatmap.collections[0]
        np.testing.assert_allclose(mesh.get_array().reshape(len(x), len(x)), maps.mean(axis=0))
