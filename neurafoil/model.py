"""Airfoil surface and force prediction with optional global station self-attention.

The FiLM-conditioned 1D ResNet preserves chordwise resolution. Both variants
use identical field heads and global mean pooling for lift and drag.
"""

from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

Predictions = tuple[Tensor, Tensor, Tensor]
PredictionsWithMaps = tuple[Tensor, Tensor, Tensor, Tensor | None]

N_GEOMETRY_CHANNELS = 5  # upper_y, lower_y, thickness, camber, x/c
N_FLOW_PARAMS = 3  # sin(AoA), cos(AoA), Re_norm
DEFAULT_ENCODER_CHANNELS = (48, 96, 128)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation.

    Maps global condition vector to per-channel scale (γ) and shift (β),
    then applies ``γ * features + β``.
    """

    def __init__(self, n_params: int, n_channels: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(n_params, n_channels),
            nn.ReLU(inplace=True),
            nn.Linear(n_channels, 2 * n_channels),
        )
        # Initialize FiLM to the identity: γ=1, β=0.
        affine = cast(nn.Linear, self.fc[-1])
        nn.init.zeros_(affine.weight)
        nn.init.zeros_(affine.bias)
        nn.init.ones_(affine.bias[:n_channels])

    def forward(self, features: Tensor, params: Tensor) -> Tensor:
        """features: [B, C, L],  params: [B, P]  →  [B, C, L]"""
        gamma_beta: Tensor = self.fc(params)  # [B, 2C]
        gamma, beta = gamma_beta.chunk(2, dim=1)  # [B, C] each
        return gamma.unsqueeze(-1) * features + beta.unsqueeze(-1)


class ResBlock1d(nn.Module):
    """Pre-activation residual block with FiLM conditioning."""

    def __init__(
        self, channels: int, kernel_size: int = 3, n_params: int = N_FLOW_PARAMS, dropout: float = 0.05
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.film = FiLM(n_params, channels)
        self.drop = nn.Dropout1d(p=dropout)

    def forward(self, x: Tensor, params: Tensor) -> Tensor:
        residual = x
        out: Tensor = F.gelu(self.bn1(x))
        out = self.conv1(out)
        out = self.drop(F.gelu(self.bn2(out)))
        out = self.conv2(out)
        out = self.film(out + residual, params)
        return out


class ConvBlock1d(nn.Module):
    """Conv1d → BN → GELU → FiLM, with optional channel change."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, n_params: int = N_FLOW_PARAMS) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.film = FiLM(n_params, out_ch)

    def forward(self, x: Tensor, params: Tensor) -> Tensor:
        out = F.gelu(self.bn(self.conv(x)))
        conditioned: Tensor = self.film(out, params)
        return conditioned


class CpHead(nn.Module):
    """Refine encoder features into upper/lower Cp curves."""

    def __init__(self, in_ch: int, branches: int = 2) -> None:
        super().__init__()
        mid_ch = max(32, in_ch // 2)
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, mid_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(mid_ch),
            nn.GELU(),
            nn.Conv1d(mid_ch, branches, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        curves: Tensor = self.net(x)
        return curves


class CfHead(CpHead):
    """Refine encoder features into upper/lower signed drag-direction Cf curves."""


class StationSelfAttention(nn.Module):
    """Mix every pair of chord stations independently within each airfoil.

    Normalize the channel vector at each station. The residual preserves the
    local features for all three heads. Position enters via the physical x/c
    input to the convolutional encoder.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 4:
            raise ValueError("Self-attention requires an encoder width divisible by 4")
        self.norm = nn.LayerNorm(channels)
        self.mha = nn.MultiheadAttention(channels, num_heads=4, dropout=0.0, batch_first=True)

    def forward(self, x: Tensor, *, return_weights: bool = False) -> tuple[Tensor, Tensor | None]:
        """Return [B, C, N] features and optional [B, heads, target, source] weights."""
        # Convolution is channels-first. Attention treats stations as tokens.
        tokens = self.norm(x.transpose(1, 2))
        context, weights = self.mha(
            tokens, tokens, tokens, need_weights=return_weights, average_attn_weights=False
        )
        return x + context.transpose(1, 2), weights


class ScalarHead(nn.Module):
    """Predict Cl and Cd with the same global mean in both variants."""

    def __init__(self, in_ch: int, n_params: int = N_FLOW_PARAMS, n_coeffs: int = 2) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(in_ch + n_params, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, n_coeffs),
        )

    def forward(self, features: Tensor, flow_params: Tensor) -> Tensor:
        pooled = self.pool(features).squeeze(-1)
        coefficients: Tensor = self.head(torch.cat((pooled, flow_params), dim=1))
        return coefficients


class AirfoilCpNet(nn.Module):
    """Predict Cp, drag-direction Cf, and (Cl, Cd) from geometry and flow.

    Set attention=True to insert one four-head residual self-attention block
    after the last residual convolution and before the three prediction heads.
    """

    def __init__(
        self,
        in_channels: int = N_GEOMETRY_CHANNELS,
        n_params: int = N_FLOW_PARAMS,
        n_coeffs: int = 2,
        encoder_channels: tuple[int, int, int] = DEFAULT_ENCODER_CHANNELS,
        attention: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(attention, bool):
            raise TypeError("attention must be a boolean selecting encoder self-attention")
        if len(encoder_channels) != 3:
            raise ValueError("encoder_channels must contain exactly three widths.")
        c1, c2, c3 = [int(c) for c in encoder_channels]
        if min(c1, c2, c3) <= 0:
            raise ValueError("encoder channel widths must be positive integers.")
        self.encoder_channels = (c1, c2, c3)

        # Encoder
        self.stage1 = ConvBlock1d(in_channels, c1, kernel_size=7, n_params=n_params)
        self.res1 = ResBlock1d(c1, kernel_size=5, n_params=n_params)

        self.stage2 = ConvBlock1d(c1, c2, kernel_size=5, n_params=n_params)
        self.res2 = ResBlock1d(c2, kernel_size=3, n_params=n_params)

        self.stage3 = ConvBlock1d(c2, c3, kernel_size=3, n_params=n_params)
        self.res3 = ResBlock1d(c3, kernel_size=3, n_params=n_params)

        # Heads
        self.cp_head = CpHead(c3, branches=2)
        self.cf_head = CfHead(c3, branches=2)
        self.scalar_head = ScalarHead(c3, n_params=n_params, n_coeffs=n_coeffs)

        # Initialize all shared layers first. Construct on CPU and restore its
        # random stream so shuffling, reflection and dropout remain paired.
        self.station_attention: StationSelfAttention | None = None
        if attention:
            with torch.random.fork_rng(devices=[]):
                self.station_attention = StationSelfAttention(c3)

    def forward(
        self, geometry: Tensor, flow_params: Tensor, *, return_weights: bool = False
    ) -> Predictions | PredictionsWithMaps:
        """Map geometry [B, 5, N] and flow [B, 3] to surface fields and forces.

        Cp and Cf have shape [B, 2, N] and coefficients have shape [B, 2].
        With return_weights=True, the fourth output is the per-head attention
        map [B, 4, N, N] for the augmented encoder and None for the CNN.
        """
        x = self.stage1(geometry, flow_params)
        x = self.res1(x, flow_params)

        x = self.stage2(x, flow_params)
        x = self.res2(x, flow_params)

        x = self.stage3(x, flow_params)
        x = self.res3(x, flow_params)

        weights = None
        if self.station_attention is not None:
            x, weights = self.station_attention(x, return_weights=return_weights)

        cp = self.cp_head(x)
        cf = self.cf_head(x)
        coeffs = self.scalar_head(x, flow_params)
        if return_weights:
            return cp, cf, coeffs, weights
        return cp, cf, coeffs
