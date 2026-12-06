"""TSception front end, the TSception classifier, and ST-TransNet.

TSception reference:
    Y. Ding et al., "TSception: Capturing Temporal Dynamics and Spatial Asymmetry
    From EEG for Emotion Recognition", IEEE Trans. Affective Computing, 2022.

TSception has two stages (input: batch x 1 x channels x time):

    Temporal (multi-scale)  three parallel convolutions with kernels of 1/2, 1/4
                            and 1/8 s, each followed by LeakyReLU and average
                            pooling; outputs concatenated along time.
    Spatial (multi-scale)   one kernel spanning all channels (global) and one
                            spanning half the channels with a matching stride
                            (one output per half). Outputs stacked along the
                            "channel" axis, giving 3 spatial rows.

Note on the half-channel kernel: the paper orders electrodes so that the two
halves are the left and right hemispheres. Here the halves simply follow the
channel order of the data file.

ST-TransNet (this project) feeds the TSception feature map into a Transformer
encoder: each time step of the feature map becomes one token, so self-attention
models how the spatio-temporal features evolve across the window.
"""
import torch
import torch.nn as nn

from .layers import feature_shape, to_4d
from .transformer import TokenTransformer


def _conv_block(in_ch, out_ch, kernel, stride, pool):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride=stride),
        nn.LeakyReLU(),
        nn.AvgPool2d((1, pool), stride=(1, pool)),
    )


class TSceptionFrontEnd(nn.Module):
    """(batch, channels, time) -> (batch, num_S, 3, time')"""

    def __init__(self, n_channels, sfreq=128, num_T=15, num_S=15, pool=8, dropout=0.5):
        super().__init__()
        windows = (0.5, 0.25, 0.125)  # temporal kernel lengths in seconds
        self.temporal = nn.ModuleList(
            _conv_block(1, num_T, (1, int(w * sfreq)), 1, pool) for w in windows
        )
        self.bn_t = nn.BatchNorm2d(num_T)

        half = n_channels // 2
        self.spatial_global = _conv_block(num_T, num_S, (n_channels, 1), 1, pool // 4)
        self.spatial_half = _conv_block(num_T, num_S, (half, 1), (half, 1), pool // 4)
        self.bn_s = nn.BatchNorm2d(num_S)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = to_4d(x)
        t = torch.cat([branch(x) for branch in self.temporal], dim=-1)
        t = self.bn_t(t)
        s = torch.cat([self.spatial_global(t), self.spatial_half(t)], dim=2)
        return self.dropout(self.bn_s(s))


class TSception(nn.Module):
    """TSception classifier as in the paper: front end -> fusion conv ->
    average over time -> linear."""

    def __init__(self, n_channels, n_samples, n_classes, sfreq=128,
                 num_T=15, num_S=15, hidden=32, dropout=0.5):
        super().__init__()
        self.front = TSceptionFrontEnd(n_channels, sfreq, num_T, num_S, dropout=dropout)
        self.fusion = _conv_block(num_S, num_S, (3, 1), 1, 4)
        self.bn_f = nn.BatchNorm2d(num_S)
        self.head = nn.Sequential(
            nn.Linear(num_S, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes)
        )

    def forward(self, x):
        z = self.bn_f(self.fusion(self.front(x)))   # (batch, num_S, 1, time'')
        return self.head(z.mean(dim=-1).flatten(1))


class STTransNet(nn.Module):
    """TSception front end + Transformer encoder over time steps.

    Kept deliberately small (one encoder layer, 32-dim tokens): the window gives
    only ~17 tokens, and a larger encoder (2 layers, 64-dim) had ~10x the
    parameters of the TSception front end and overfit the training subjects.
    """

    def __init__(self, n_channels, n_samples, n_classes, sfreq=128,
                 num_T=15, num_S=15, d_model=32, n_heads=4, n_layers=1,
                 dropout=0.3, skip=False):
        super().__init__()
        self.front = TSceptionFrontEnd(n_channels, sfreq, num_T, num_S, dropout=dropout)
        S, rows, n_tokens = feature_shape(self.front, n_channels, n_samples)
        self.transformer = TokenTransformer(S * rows, n_tokens, n_classes,
                                            d_model, n_heads, n_layers, dropout, skip)

    def forward(self, x):
        return self.transformer(self.front(x))
