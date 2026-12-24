"""Airfoil surface and force prediction with optional global station self-attention.

The network reads the airfoil as five curves along the chord and works in three parts:

  geometry [B, 5, N] + flow [B, 3]
      -> encoder: three pairs of convolution blocks, 5 -> 48 -> 96 -> 128 channels
      -> self-attention over all stations (only when attention=True)
      -> three heads: Cp curves, Cf curves, and the two numbers Cl and Cd

Letters used for shapes: B is the number of airfoils in the batch, C the number of channels and N
the number of stations. A channel is one curve along the chord. The first ones have a clear
meaning (heights, thickness). The later ones are whatever the network finds useful.

The FiLM-conditioned 1D ResNet preserves chordwise resolution. This means that 200 stations go in
and 200 stations come out. Both variants use identical field heads and global mean pooling for
lift and drag, so the attention block is the only difference between them.
"""

from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# What the model returns: Cp, Cf and the coefficients. The second form also has the attention
# maps, or None for the plain CNN.
Predictions = tuple[Tensor, Tensor, Tensor]
PredictionsWithMaps = tuple[Tensor, Tensor, Tensor, Tensor | None]

# Thickness (upper - lower) and camber (their average) are computed from the scaled heights, so
# here they are features for the network and not real lengths.
N_GEOMETRY_CHANNELS = 5  # upper_y, lower_y, thickness, camber, x/c
N_FLOW_PARAMS = 3  # sin(AoA), cos(AoA), Re_norm
# How many channels the encoder uses after each of its three stages.
ENCODER_CHANNELS = (48, 96, 128)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: let the flow conditions adjust the features.

    The same airfoil behaves differently at another angle or speed, so the network must know the
    flow in every layer. FiLM does this in a simple way. A tiny network reads the flow and gives
    two numbers per channel: a scale (γ) and a shift (β). Then every station of that channel
    becomes ``γ * features + β``.

    Args:
        n_channels: Number of channels to adjust.
    """

    def __init__(self, n_channels: int) -> None:
        super().__init__()
        # The tiny network: flow (3 numbers) -> hidden layer -> 2 numbers per channel.
        self.fc = nn.Sequential(
            nn.Linear(N_FLOW_PARAMS, n_channels),
            nn.ReLU(inplace=True),
            nn.Linear(n_channels, 2 * n_channels),
        )
        # Set the last layer so that FiLM changes nothing at the start of training. All weights
        # are 0, so the flow has no effect yet. The bias is the output in that case: 1 for the
        # first half (the scales) and 0 for the second half (the shifts).
        #
        # Initialize FiLM to the identity: γ=1, β=0.
        affine = cast(nn.Linear, self.fc[-1])
        nn.init.zeros_(affine.weight)
        nn.init.zeros_(affine.bias)
        nn.init.ones_(affine.bias[:n_channels])

    def forward(self, features: Tensor, params: Tensor) -> Tensor:
        """Scale and shift every channel.

        Args:
            features: The features to adjust, [B, C, N].
            params: The flow conditions, [B, 3].

        Returns:
            The adjusted features, [B, C, N].
        """
        gamma_beta: Tensor = self.fc(params)  # [B, 2C]
        # Cut the output in two halves: the scales and the shifts.
        gamma, beta = gamma_beta.chunk(2, dim=1)  # [B, C] each
        # unsqueeze(-1) turns [B, C] into [B, C, 1]. PyTorch then repeats that single value over
        # all L stations, so a channel gets the same scale and shift everywhere.
        return gamma.unsqueeze(-1) * features + beta.unsqueeze(-1)


class ResBlock1d(nn.Module):
    """Pre-activation residual block with FiLM conditioning.

    "Residual" means that the block adds its result to its input. It only has to learn a
    correction, which makes deep networks much easier to train. "Pre-activation" means that the
    normalization and the activation come before each convolution.

    Args:
        channels: Number of channels. It is the same for input and output.
        kernel_size: How many neighboring stations each convolution looks at. Must be odd.
    """

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        # With an odd kernel and this padding, the output has as many stations as the input.
        pad = kernel_size // 2
        # BatchNorm keeps the values in a healthy range. bias=False because BatchNorm already has
        # its own shift, so a second one in the convolution would do nothing.
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.film = FiLM(channels)
        # Dropout1d switches off whole channels at random during training. The network then cannot
        # rely on a single channel, which reduces overfitting. It is off during prediction.
        self.drop = nn.Dropout1d(p=0.05)

    def forward(self, x: Tensor, params: Tensor) -> Tensor:
        """Refine the features and add them to the input.

        Args:
            x: Features, [B, C, N].
            params: The flow conditions, [B, 3].

        Returns:
            Refined features, [B, C, N].
        """
        # Keep the input, we add it back at the end.
        residual = x
        # GELU is the non-linear step. Without it, stacked convolutions would collapse into a
        # single one. A convolution mixes each station with its neighbors.
        out: Tensor = F.gelu(self.bn1(x))
        out = self.conv1(out)
        out = self.drop(F.gelu(self.bn2(out)))
        out = self.conv2(out)
        # Add the input back, then let the flow scale and shift the sum.
        out = self.film(out + residual, params)
        return out


class ConvBlock1d(nn.Module):
    """Conv1d → BN → GELU → FiLM, with a change in the number of channels.

    Each encoder stage starts with this block. Its job is to increase the number of channels, for
    example from 5 to 48. ResBlock1d then refines the result at the same width.

    Args:
        in_ch: Number of input channels.
        out_ch: Number of output channels.
        kernel_size: How many neighboring stations the convolution looks at. Must be odd.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.film = FiLM(out_ch)

    def forward(self, x: Tensor, params: Tensor) -> Tensor:
        """Compute the new channels and let the flow adjust them.

        Args:
            x: Features, [B, in_ch, N].
            params: The flow conditions, [B, 3].

        Returns:
            Features with the new number of channels, [B, out_ch, N].
        """
        out = F.gelu(self.bn(self.conv(x)))
        conditioned: Tensor = self.film(out, params)
        return conditioned


class SurfaceHead(nn.Module):
    """Refine encoder features into one curve for the upper and one for the lower surface.

    A head is the last part of the network. It turns the shared features into one kind of answer.
    This one gives one value per station for each of the two surfaces. The model has two of them,
    one for Cp and one for signed drag-direction Cf, each with its own weights.

    Args:
        in_ch: Number of channels that come out of the encoder.
    """

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        # Use half of the input channels in the middle.
        mid_ch = in_ch // 2
        # The first convolution looks at 5 neighboring stations. The last one has kernel size 1,
        # so it handles each station alone and combines the channels into 2 curves. It has no
        # activation after it, because the answer may be any positive or negative number.
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, mid_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(mid_ch),
            nn.GELU(),
            nn.Conv1d(mid_ch, 2, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Turn the features into two curves.

        Args:
            x: Encoder features, [B, in_ch, N].

        Returns:
            One value per station and surface, [B, 2, N], upper surface first.
        """
        curves: Tensor = self.net(x)
        return curves


class StationSelfAttention(nn.Module):
    """Mix every pair of chord stations independently within each airfoil.

    A convolution only sees a few neighbors. Self-attention lets every station look at every other
    station in one step, so the tail can use information from the nose.

    For each station the layer makes three vectors:

    - Query: what am I looking for?
    - Key: what do I offer?
    - Value: the information I pass on.

    A station compares its query with the keys of all stations. A better match gives a larger
    weight. The weights of one station add up to 1, and its new information is the weighted
    average of all values. Four "heads" do this in parallel, so each one can learn to look for
    something else.

    Normalize the channel vector at each station. The residual preserves the local features for
    all three heads. Position enters via the physical x/c input to the convolutional encoder. That
    matters because attention by itself does not know the order of the stations.

    Args:
        channels: Number of channels. Must be divisible by 4, the number of heads.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        # The channels are divided evenly among the 4 heads (128 / 4 = 32 each).
        # batch_first=True means the layer expects [B, N, C]. Dropout is 0 so that this variant
        # does not use extra random numbers, which would break the fair comparison with the CNN.
        self.mha = nn.MultiheadAttention(channels, num_heads=4, dropout=0.0, batch_first=True)

    def forward(self, x: Tensor, *, return_weights: bool = False) -> tuple[Tensor, Tensor | None]:
        """Let every station collect information from all stations.

        Args:
            x: Encoder features, [B, C, N].
            return_weights: Also return the attention maps. They are large, so they are off by
                default.

        Returns:
            The new features [B, C, N], and the weights [B, heads, target, source] or None.
        """
        # transpose(1, 2) swaps channels and stations: [B, C, N] becomes [B, N, C]. A "token" is
        # one item in the sequence, here one station described by its C channels.
        #
        # Convolution is channels-first. Attention treats stations as tokens.
        tokens = self.norm(x.transpose(1, 2))
        # Queries, keys and values all come from the same tokens. That is the "self" in
        # self-attention. average_attn_weights=False keeps one map per head.
        context, weights = self.mha(
            tokens, tokens, tokens, need_weights=return_weights, average_attn_weights=False
        )
        # Swap back to [B, C, N] and add the input (the residual).
        return x + context.transpose(1, 2), weights


class ScalarHead(nn.Module):
    """Predict Cl and Cd with the same global mean in both variants.

    Lift and drag are two numbers for the whole airfoil, not curves. So first average each channel
    over all stations, then let a small network turn those averages into two numbers.

    Args:
        in_ch: Number of channels that come out of the encoder.
    """

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        # Averages over all stations: [B, C, N] becomes [B, C, 1].
        self.pool = nn.AdaptiveAvgPool1d(1)
        # Three fully connected layers that narrow down to 2 numbers. Dropout switches off random
        # values during training to reduce overfitting.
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
        """Average over the stations and predict the two forces.

        Args:
            features: Encoder features, [B, C, N].
            flow_params: The flow conditions, [B, 3].

        Returns:
            Lift and drag, [B, 2].
        """
        # squeeze(-1) removes the last dimension of size 1: [B, C, 1] becomes [B, C].
        pooled = self.pool(features).squeeze(-1)
        # Put the flow next to the averages, because lift depends directly on the angle.
        coefficients: Tensor = self.head(torch.cat((pooled, flow_params), dim=1))
        return coefficients


class AirfoilCpNet(nn.Module):
    """Predict Cp, drag-direction Cf, and (Cl, Cd) from geometry and flow.

    This is the full model. It connects the blocks defined above.

    Args:
        attention: True inserts one four-head residual self-attention block after the last
            residual convolution and before the three prediction heads. False gives the plain CNN.

    Raises:
        TypeError: If attention is not True or False.
    """

    def __init__(self, attention: bool = False) -> None:
        super().__init__()
        # Be strict here: a value such as "pool" or 1 would also count as "true" in Python and
        # would silently select the wrong model.
        if not isinstance(attention, bool):
            raise TypeError("attention must be a boolean selecting encoder self-attention")
        c1, c2, c3 = ENCODER_CHANNELS

        # Three stages, each with one block that widens the channels and one that refines them.
        # The kernels are larger at first (7 and 5) to catch the general shape, then smaller (3).
        #
        # Every convolution lets a station see slightly further. After all encoder layers it sees
        # 29 stations, and 33 after the head: 16 on each side. For the Cp and Cf curves, the CNN
        # cannot see beyond that.
        self.stage1 = ConvBlock1d(N_GEOMETRY_CHANNELS, c1, kernel_size=7)
        self.res1 = ResBlock1d(c1, kernel_size=5)

        self.stage2 = ConvBlock1d(c1, c2, kernel_size=5)
        self.res2 = ResBlock1d(c2, kernel_size=3)

        self.stage3 = ConvBlock1d(c2, c3, kernel_size=3)
        self.res3 = ResBlock1d(c3, kernel_size=3)

        # Three heads that all read the same encoder output.
        self.cp_head = SurfaceHead(c3)
        self.cf_head = SurfaceHead(c3)
        self.scalar_head = ScalarHead(c3)

        # Creating a layer uses random numbers for its first weights. We want both variants to
        # start with the same shared weights and to see the same random numbers later. So the
        # attention layer is created last, and fork_rng puts the random generator back to where it
        # was before.
        #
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

        All inputs and outputs are scaled values. Use predict in inference.py to get real ones.

        Args:
            geometry: The five input curves, [B, 5, N].
            flow_params: The flow conditions, [B, 3].
            return_weights: Also return the attention maps.

        Returns:
            Cp [B, 2, N], Cf [B, 2, N] and the coefficients [B, 2]. With return_weights=True there
            is a fourth output: the attention map of each head [B, 4, N, N], or None for the CNN.
        """
        # Pass the curves through the encoder. The flow goes into every block (see FiLM). x
        # changes from [B, 5, N] to [B, 48, N], then [B, 96, N], then [B, 128, N].
        x = self.stage1(geometry, flow_params)
        x = self.res1(x, flow_params)

        x = self.stage2(x, flow_params)
        x = self.res2(x, flow_params)

        x = self.stage3(x, flow_params)
        x = self.res3(x, flow_params)

        # Only the augmented model does this step. The CNN skips it.
        weights = None
        if self.station_attention is not None:
            x, weights = self.station_attention(x, return_weights=return_weights)

        # All heads read the same features, now with or without global information.
        cp = self.cp_head(x)
        cf = self.cf_head(x)
        coeffs = self.scalar_head(x, flow_params)
        if return_weights:
            return cp, cf, coeffs, weights
        return cp, cf, coeffs
