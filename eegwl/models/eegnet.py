"""EEGNet and the EEGNet-Transformer hybrid.

EEGNet reference:
    V. J. Lawhern et al., "EEGNet: a compact convolutional neural network for
    EEG-based brain-computer interfaces", Journal of Neural Engineering, 2018.
    Original Keras implementation: https://github.com/vlawhern/arl-eegmodels

Layout of EEGNet (input: batch x 1 x channels x time):

    Block 1  temporal conv (1 x fs/2)      -> learns frequency filters
             depthwise conv (channels x 1) -> learns a spatial filter per frequency filter
             BN, ELU, avg-pool (1 x 4), dropout
    Block 2  separable conv (1 x 16)       -> summarises each feature map over time
             BN, ELU, avg-pool (1 x 8), dropout
    Head     flatten -> linear (max-norm 0.25)

EEGNet-Transformer (this project) uses blocks 1-2 as a front end with a smaller
final pooling (1 x 2), so a 1-second window gives 16 time steps; each time step
becomes a token for the Transformer encoder in ``transformer.py``.
"""
import torch.nn as nn

from .layers import Conv2dMaxNorm, LinearMaxNorm, feature_shape, to_4d
from .transformer import TokenTransformer


class EEGNetFrontEnd(nn.Module):
    """(batch, channels, time) -> (batch, F2, 1, time')"""

    def __init__(self, n_channels, sfreq=128, F1=8, D=2, F2=16, dropout=0.5, pool2=8):
        super().__init__()
        k_temporal = sfreq // 2  # half a second, as in the paper
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k_temporal), padding=(0, k_temporal // 2), bias=False),
            nn.BatchNorm2d(F1),
            Conv2dMaxNorm(F1, F1 * D, (n_channels, 1), groups=F1, bias=False, max_norm=1.0),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            # separable conv = depthwise temporal conv + pointwise conv
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, pool2)),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block2(self.block1(to_4d(x)))


class EEGNet(nn.Module):
    def __init__(self, n_channels, n_samples, n_classes, sfreq=128,
                 F1=8, D=2, F2=16, dropout=0.5):
        super().__init__()
        self.front = EEGNetFrontEnd(n_channels, sfreq, F1, D, F2, dropout)
        n_features = 1
        for d in feature_shape(self.front, n_channels, n_samples):
            n_features *= d
        self.classifier = LinearMaxNorm(n_features, n_classes, max_norm=0.25)

    def forward(self, x):
        return self.classifier(self.front(x).flatten(1))


class EEGNetTransformer(nn.Module):
    """EEGNet front end + Transformer encoder over time steps."""

    def __init__(self, n_channels, n_samples, n_classes, sfreq=128,
                 F1=8, D=2, F2=16, cnn_dropout=0.5, pool2=2,
                 d_model=32, n_heads=4, n_layers=1, dropout=0.3, skip=False):
        super().__init__()
        self.front = EEGNetFrontEnd(n_channels, sfreq, F1, D, F2, cnn_dropout, pool2)
        F, rows, n_tokens = feature_shape(self.front, n_channels, n_samples)
        self.transformer = TokenTransformer(F * rows, n_tokens, n_classes,
                                            d_model, n_heads, n_layers, dropout, skip)

    def forward(self, x):
        return self.transformer(self.front(x))
