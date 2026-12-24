"""Check paired initialization and how station attention affects the three outputs."""

import unittest
from typing import cast

import torch
from torch import nn

from neurafoil.data.grid import CHEBYSHEV
from neurafoil.model import AirfoilCpNet, StationSelfAttention


class ModelTest(unittest.TestCase):
    def test_attention_requires_a_boolean(self) -> None:
        # A text or a number must not count as True.
        for value in ("pool", "none", 1, None):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                AirfoilCpNet(attention=cast(bool, value))

    def test_paired_initialization(self) -> None:
        # Build both variants from the same seed. The random generator must end in the same state,
        # and all layers that both have must start with the same weights.
        torch.manual_seed(42)
        baseline = AirfoilCpNet()
        state = torch.get_rng_state()
        torch.manual_seed(42)
        variant = AirfoilCpNet(attention=True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIsNone(baseline.station_attention)
        self.assertIsInstance(variant.station_attention, StationSelfAttention)
        shared = baseline.state_dict()
        extended = variant.state_dict()
        for key, tensor in shared.items():
            self.assertTrue(torch.equal(tensor, extended[key]), key)
        # The number of weights is part of the documentation, so check it here.
        for model, count in [(baseline, 462454), (variant, 528758)]:
            self.assertIsInstance(model.scalar_head.pool, nn.AdaptiveAvgPool1d)
            self.assertEqual(model.scalar_head.pool.output_size, 1)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)

    def test_training_keeps_dropout_and_batch_randomness_paired(self) -> None:
        # Run one training step for each variant. If the attention block used extra random
        # numbers, the two states would be different.
        geometry = torch.randn(2, 5, 65)
        flow = torch.randn(2, 3)
        states = []
        for enabled in (False, True):
            torch.manual_seed(42)
            model = AirfoilCpNet(attention=enabled).train()
            model(geometry, flow)
            states.append(torch.get_rng_state())
        self.assertTrue(torch.equal(*states))

    @torch.no_grad()
    def test_attention_maps_are_per_airfoil_and_preserve_predictions(self) -> None:
        torch.manual_seed(13)
        n = len(CHEBYSHEV)
        geometry, flow = torch.randn(2, 5, n), torch.randn(2, 3)
        for enabled in (False, True):
            model = AirfoilCpNet(attention=enabled).eval()
            # Asking for the attention maps must not change the predictions.
            predictions = model(geometry, flow)
            cp, cf, coeffs, maps = model(geometry, flow, return_weights=True)
            torch.testing.assert_close(predictions, (cp, cf, coeffs), rtol=1e-5, atol=1e-6)
            self.assertEqual(cp.shape, (2, 2, n))
            self.assertEqual(cf.shape, cp.shape)
            self.assertEqual(coeffs.shape, (2, 2))
            if not enabled:
                self.assertIsNone(maps)
                continue
            # Each row of a map must be a valid set of weights: none negative, and a sum of 1.
            self.assertEqual(maps.shape, (2, 4, n, n))
            self.assertTrue((maps >= 0).all().item())
            torch.testing.assert_close(maps.sum(dim=-1), torch.ones(2, 4, n))

            # Changing another case in the batch must leave this airfoil untouched.
            geometry[1].zero_()
            flow[1].zero_()
            changed = model(geometry, flow, return_weights=True)
            for before, after in zip((cp, cf, coeffs, maps), changed, strict=True):
                torch.testing.assert_close(before[0], after[0])

    def test_attention_connects_distant_stations_to_both_surface_heads(self) -> None:
        # Ask how the prediction at the middle station (32) depends on each input station. For the
        # CNN, stations 0 to 15 are too far away, so their effect must be exactly 0. With
        # attention, they must have some effect.
        torch.manual_seed(7)
        geometry = torch.randn(1, 5, 65, requires_grad=True)
        flow = torch.randn(1, 3)
        # Evaluation freezes BatchNorm, so only attention can cross the 16-station radius.
        for enabled in (False, True):
            cp, cf, _ = AirfoilCpNet(attention=enabled).eval()(geometry, flow)
            for field in (cp, cf):
                (grad,) = torch.autograd.grad(field[0, 0, 32], geometry, retain_graph=True)
                self.assertGreater(grad[..., 32].abs().sum().item(), 0)
                distant = grad[..., :16].abs().sum().item()
                if enabled:
                    self.assertGreater(distant, 0)
                else:
                    self.assertEqual(distant, 0)

    def test_each_head_trains_query_key_and_value_projections(self) -> None:
        # Check that every part of the attention layer can learn. A gradient of 0 would mean that
        # a part is not connected to the output. The query, key and value weights are stored in
        # one matrix, so split it into three.
        torch.manual_seed(11)
        model = AirfoilCpNet(attention=True).eval()
        attention = model.station_attention
        if attention is None or attention.mha.in_proj_weight is None:
            self.fail("Expected joint query, key and value projections")
        cp, cf, coeffs = model(torch.randn(1, 5, 65), torch.randn(1, 3))
        for output in (cp, cf, coeffs):
            (gradient,) = torch.autograd.grad(
                output.square().mean(), attention.mha.in_proj_weight, retain_graph=True
            )
            for projection in gradient.chunk(3, dim=0):
                self.assertGreater(projection.abs().sum().item(), 0)
