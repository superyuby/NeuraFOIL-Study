"""FiLM-conditioned 1D ResNet with optional self-attention over chord stations.

Geometry [B, 5, N] and flow [B, 3] feed three stages with widths 48, 96 and 128.
B counts airfoils, C channels and N stations. The encoder preserves N at every stage.
Both variants use the same field heads and global mean pooling for lift and drag.
"""

from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

Predictions = tuple[Tensor, Tensor, Tensor]
PredictionsWithMaps = tuple[Tensor, Tensor, Tensor, Tensor | None]

# Thickness and camber are computed from scaled surface ordinates.
N_GEOMETRY_CHANNELS = 5  # upper_y, lower_y, thickness, camber, x/c
N_FLOW_PARAMS = 3  # sin(AoA), cos(AoA), Re_norm
ENCODER_CHANNELS = (48, 96, 128)


class FiLM(nn.Module):
    """Condition each channel on the flow with one scale and shift shared across stations."""

    def __init__(self, n_channels: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(N_FLOW_PARAMS, n_channels),
            nn.ReLU(inplace=True),
            nn.Linear(n_channels, 2 * n_channels),
        )
        # Start from the identity (γ=1, β=0) for all flow conditions.
        affine = cast(nn.Linear, self.fc[-1])
        nn.init.zeros_(affine.weight)
        nn.init.zeros_(affine.bias)
        nn.init.ones_(affine.bias[:n_channels])

    def forward(self, features: Tensor, params: Tensor) -> Tensor:
        """Apply flow parameters [B, 3] to features [B, C, N] without changing their shape."""
        gamma_beta: Tensor = self.fc(params)  # [B, 2C]
        gamma, beta = gamma_beta.chunk(2, dim=1)  # [B, C] each
        return gamma.unsqueeze(-1) * features + beta.unsqueeze(-1)


class ResBlock1d(nn.Module):
    """Pre-activation residual block with an odd kernel and FiLM after the skip connection."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.film = FiLM(channels)
        self.drop = nn.Dropout1d(p=0.05)

    def forward(self, x: Tensor, params: Tensor) -> Tensor:
        """Refine features [B, C, N] conditioned on flow [B, 3]."""
        residual = x
        out: Tensor = F.gelu(self.bn1(x))
        out = self.conv1(out)
        out = self.drop(F.gelu(self.bn2(out)))
        out = self.conv2(out)
        out = self.film(out + residual, params)
        return out


class ConvBlock1d(nn.Module):
    """Change encoder width using an odd convolution kernel to preserve station count."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.film = FiLM(out_ch)

    def forward(self, x: Tensor, params: Tensor) -> Tensor:
        """Map [B, in_ch, N] to [B, out_ch, N] conditioned on flow [B, 3]."""
        out = F.gelu(self.bn(self.conv(x)))
        conditioned: Tensor = self.film(out, params)
        return conditioned


class SurfaceHead(nn.Module):
    """Predict upper and lower surfaces of either Cp or signed drag-direction Cf."""

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        mid_ch = in_ch // 2
        # Leave the final projection linear so both signs are possible.
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, mid_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(mid_ch),
            nn.GELU(),
            nn.Conv1d(mid_ch, 2, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Project [B, in_ch, N] to [B, 2, N], upper surface first."""
        curves: Tensor = self.net(x)
        return curves


class StationSelfAttention(nn.Module):
    """Mix stations within each airfoil using residual four-head self-attention.

    LayerNorm acts on the channels of each station. The encoder's physical x/c input
    provides positional information. The channel count must be divisible by four.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        # Zero attention dropout keeps the two variants' random streams paired.
        self.mha = nn.MultiheadAttention(channels, num_heads=4, dropout=0.0, batch_first=True)

    def forward(self, x: Tensor, *, return_weights: bool = False) -> tuple[Tensor, Tensor | None]:
        """Return features [B, C, N] and optional weights [B, heads, target, source]."""
        # Attention treats stations as tokens [B, N, C].
        tokens = self.norm(x.transpose(1, 2))
        context, weights = self.mha(
            tokens, tokens, tokens, need_weights=return_weights, average_attn_weights=False
        )
        return x + context.transpose(1, 2), weights


class ScalarHead(nn.Module):
    """Predict Cl and Cd directly from globally averaged features and flow conditions."""

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(in_ch + N_FLOW_PARAMS, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2),
        )

    def forward(self, features: Tensor, flow_params: Tensor) -> Tensor:
        """Map features [B, C, N] and flow [B, 3] to coefficients [B, 2]."""
        pooled = self.pool(features).squeeze(-1)
        coefficients: Tensor = self.head(torch.cat((pooled, flow_params), dim=1))
        return coefficients


class AirfoilCpNet(nn.Module):
    """Predict Cp, drag-direction Cf and (Cl, Cd) from geometry and flow.

    Setting attention=True inserts a residual self-attention block between the
    last convolutional stage and the three prediction heads.
    """

    def __init__(self, attention: bool = False) -> None:
        super().__init__()
        # Reject legacy pooling flags that could silently select the wrong variant.
        if not isinstance(attention, bool):
            raise TypeError("attention must be a boolean selecting encoder self-attention")
        c1, c2, c3 = ENCODER_CHANNELS

        # At inference the CNN sees up to 29 stations in the encoder and 33 after a field head.
        self.stage1 = ConvBlock1d(N_GEOMETRY_CHANNELS, c1, kernel_size=7)
        self.res1 = ResBlock1d(c1, kernel_size=5)

        self.stage2 = ConvBlock1d(c1, c2, kernel_size=5)
        self.res2 = ResBlock1d(c2, kernel_size=3)

        self.stage3 = ConvBlock1d(c2, c3, kernel_size=3)
        self.res3 = ResBlock1d(c3, kernel_size=3)

        self.cp_head = SurfaceHead(c3)
        self.cf_head = SurfaceHead(c3)
        self.scalar_head = ScalarHead(c3)

        # Initialize all shared layers first. Construct on CPU and restore its
        # random stream so shuffling, reflection and dropout remain paired.
        self.station_attention: StationSelfAttention | None = None
        if attention:
            with torch.random.fork_rng(devices=[]):
                self.station_attention = StationSelfAttention(c3)

    def forward(
        self, geometry: Tensor, flow_params: Tensor, *, return_weights: bool = False
    ) -> Predictions | PredictionsWithMaps:
        """Map geometry and flow to surface fields and forces.

        Inputs and outputs are scaled. Use neurafoil.inference.predict for physical units.

        Args:
            geometry: The five input curves, [B, 5, N].
            flow_params: The flow conditions, [B, 3].
            return_weights: Also return the attention maps.

        Returns:
            Cp [B, 2, N], Cf [B, 2, N] and the coefficients [B, 2]. With return_weights=True there
            is a fourth output: the attention map of each head [B, 4, N, N], or None for the CNN.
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
