"""
1D encoder for airfoil Cp/Cf-distribution and coefficient prediction.

Inputs:
    geometry:    [B, 5, 200]  - upper_y, lower_y, thickness, camber, x/c
    flow_params: [B, 3]       - sin(AoA), cos(AoA), Re_norm

Outputs:
    cp:     [B, 2, 200]  - upper/lower surface Cp distributions
    cf:     [B, 2, 200]  - upper/lower surface Cf_drag (signed drag-direction skin-friction coefficient)
    coeffs: [B, 2]       - Cl, Cd

Architecture:
    1D ResNet backbone with FiLM (Feature-wise Linear Modulation)
    conditioning on flow parameters.  Three task-specific heads:
    - CpHead:     Conv1d refinement → [B, 2, 200]
    - CfHead:     Conv1d refinement → [B, 2, 200]
    - ScalarHead: mean or learned attention pooling + MLP → [B, 2]
"""

import torch
import torch.nn.functional as F
from torch import nn

N_GEOMETRY_CHANNELS = 5  # upper_y, lower_y, thickness, camber, x/c
N_FLOW_PARAMS = 3  # sin(AoA), cos(AoA), Re_norm
DEFAULT_ENCODER_CHANNELS = (48, 96, 128)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation.

    Maps global condition vector to per-channel scale (γ) and shift (β),
    then applies ``γ * features + β``.
    """

    def __init__(self, n_params, n_channels):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(n_params, n_channels),
            nn.ReLU(inplace=True),
            nn.Linear(n_channels, 2 * n_channels),
        )
        # Initialize close to identity: γ≈1, β≈0
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)
        nn.init.ones_(self.fc[-1].bias[:n_channels])

    def forward(self, features, params):
        """features: [B, C, L],  params: [B, P]  →  [B, C, L]"""
        gamma_beta = self.fc(params)  # [B, 2C]
        gamma, beta = gamma_beta.chunk(2, dim=1)  # [B, C] each
        return gamma.unsqueeze(-1) * features + beta.unsqueeze(-1)


class ResBlock1d(nn.Module):
    """Pre-activation residual block with optional FiLM conditioning."""

    def __init__(self, channels, kernel_size=3, n_params=N_FLOW_PARAMS, dropout=0.05):
        super().__init__()
        pad = kernel_size // 2
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.film = FiLM(n_params, channels)
        self.drop = nn.Dropout1d(p=dropout)

    def forward(self, x, params):
        residual = x
        out = F.gelu(self.bn1(x))
        out = self.conv1(out)
        out = self.drop(F.gelu(self.bn2(out)))
        out = self.conv2(out)
        out = self.film(out + residual, params)
        return out


class ConvBlock1d(nn.Module):
    """Conv1d → BN → GELU → FiLM, with optional channel change."""

    def __init__(self, in_ch, out_ch, kernel_size=5, n_params=N_FLOW_PARAMS):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.film = FiLM(n_params, out_ch)

    def forward(self, x, params):
        out = F.gelu(self.bn(self.conv(x)))
        return self.film(out, params)


class CpHead(nn.Module):
    """Refine encoder features into upper/lower Cp curves."""

    def __init__(self, in_ch, branches=2):
        super().__init__()
        mid_ch = max(32, in_ch // 2)
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, mid_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(mid_ch),
            nn.GELU(),
            nn.Conv1d(mid_ch, branches, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


class CfHead(CpHead):
    """Refine encoder features into upper/lower signed drag-direction Cf curves."""


class AttentionPool1d(nn.Module):
    """Pool chord stations with one learned query and identity keys and values.

    Starting at zero gives exactly uniform weights without consuming random
    numbers, so paired models also start with the same MLP and encoder.
    """

    def __init__(self, channels):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, channels, 1))

    def weights(self, features):
        return (features * self.query).sum(dim=1, keepdim=True).softmax(dim=-1)

    def forward(self, features):
        return (features * self.weights(features)).sum(dim=-1, keepdim=True)


class ScalarHead(nn.Module):
    """Global features + flow params → aerodynamic coefficients."""

    def __init__(self, in_ch, n_params=N_FLOW_PARAMS, n_coeffs=2, attention="none"):
        super().__init__()
        if attention not in ("none", "pool"):
            raise ValueError("attention must be 'none' or 'pool'")
        self.pool = AttentionPool1d(in_ch) if attention == "pool" else nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(in_ch + n_params, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, n_coeffs),
        )

    def forward(self, features, flow_params):
        pooled = self.pool(features).squeeze(-1)  # [B, C]
        combined = torch.cat([pooled, flow_params], dim=1)  # [B, C+P]
        return self.head(combined)


class AirfoilCpNet(nn.Module):
    """
    1D encoder with FiLM conditioning and three task heads.

    The geometry branch processes airfoil surface coordinates through
    a series of 1D convolutions and residual blocks, conditioned at
    every stage on the flow parameters (AoA, Re) via FiLM layers.

    Default Encoder widths: 5 → 48 → 96 → 128

    Heads:
        - Cp head:     Conv1d refinement → [B, 2, N]
        - Cf head:     Conv1d refinement → [B, 2, N]
        - Coeff head:  global pool + MLP → [B, 2]
    """

    def __init__(
        self,
        in_channels=N_GEOMETRY_CHANNELS,
        n_params=N_FLOW_PARAMS,
        n_coeffs=2,
        encoder_channels=DEFAULT_ENCODER_CHANNELS,
        attention=False,
    ):
        super().__init__()
        if isinstance(attention, bool):
            attention = "pool" if attention else "none"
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
        self.attention = attention
        self.scalar_head = ScalarHead(c3, n_params=n_params, n_coeffs=n_coeffs, attention=attention)

    def forward(self, geometry, flow_params, *, return_weights=False):
        """
        Args:
            geometry:    [B, 5, 200] - (upper_y, lower_y, thickness, camber, x/c)
            flow_params: [B, 3]      - (sin_aoa, cos_aoa, re_norm)

        Returns:
            cp:     [B, 2, 200]
            cf:     [B, 2, 200]
            coeffs: [B, 2]
            weights: [B, 200] only when return_weights=True
        """
        x = self.stage1(geometry, flow_params)
        x = self.res1(x, flow_params)

        x = self.stage2(x, flow_params)
        x = self.res2(x, flow_params)

        x = self.stage3(x, flow_params)
        x = self.res3(x, flow_params)

        cp = self.cp_head(x)
        cf = self.cf_head(x)
        coeffs = self.scalar_head(x, flow_params)
        if return_weights:
            if self.attention == "pool":
                weights = self.scalar_head.pool.weights(x).squeeze(1)
            else:
                weights = torch.full_like(x[:, 0], 1.0 / x.shape[-1])
            return cp, cf, coeffs, weights
        return cp, cf, coeffs
