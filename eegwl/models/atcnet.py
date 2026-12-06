"""ATCNet-style head and the two ATCNet hybrids.

ATCNet reference:
    H. Altaheri, G. Muhammad and M. Alsulaiman, "Physics-informed attention
    temporal convolutional network for EEG-based motor imagery classification",
    IEEE Trans. Industrial Informatics, 2023.

ATCNet's idea after its convolutional block: cut the feature sequence into
several overlapping windows; in each window apply multi-head self-attention and
then a temporal convolutional network (TCN, causal dilated convolutions with
residual connections); take the TCN output at the last time step of each window
and average the windows before classifying.

``ATCHead`` implements that idea on top of any CNN front end. Differences from
the paper, to keep the model small for 1-second windows: the windows share one
set of attention/TCN weights, and the front end is TSception or EEGNet instead
of ATCNet's own convolutional block.
"""
import torch
import torch.nn as nn

from .eegnet import EEGNetFrontEnd
from .layers import feature_shape
from .tsception import TSceptionFrontEnd


class CausalConvBlock(nn.Module):
    """Two causal dilated 1-D convolutions with a residual connection."""

    def __init__(self, channels, kernel_size, dilation, dropout):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation  # left padding only = causal
        self.net = nn.ModuleList([
            nn.Sequential(nn.Conv1d(channels, channels, kernel_size, dilation=dilation),
                          nn.BatchNorm1d(channels), nn.ELU(), nn.Dropout(dropout))
            for _ in range(2)
        ])

    def forward(self, x):                       # (batch, channels, time)
        h = x
        for layer in self.net:
            h = layer(nn.functional.pad(h, (self.pad, 0)))
        return nn.functional.elu(x + h)


class ATCHead(nn.Module):
    """Sliding windows -> self-attention -> TCN -> average of windows -> linear.

    Input: (batch, features, rows, time) feature map from a CNN front end.
    skip=True adds the same CNN shortcut as ``TokenTransformer``.
    """

    def __init__(self, in_dim, n_tokens, n_classes, d_model=32, n_heads=4,
                 n_windows=3, tcn_kernel=4, tcn_blocks=2, dropout=0.3, skip=False):
        super().__init__()
        self.skip = nn.Linear(in_dim * n_tokens, n_classes) if skip else None
        self.window_len = n_tokens - n_windows + 1
        if self.window_len < 2:
            raise ValueError(f"{n_tokens} time steps is too few for {n_windows} windows")
        self.n_windows = n_windows

        self.embed = nn.Linear(in_dim, d_model)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.tcn = nn.Sequential(*[CausalConvBlock(d_model, tcn_kernel, 2 ** i, dropout)
                                   for i in range(tcn_blocks)])
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, z):
        tokens = self.embed(z.flatten(1, 2).transpose(1, 2))   # (batch, time, d_model)
        outputs = []
        for i in range(self.n_windows):
            w = tokens[:, i:i + self.window_len]
            q = self.attn_norm(w)
            w = w + self.attn_drop(self.attn(q, q, q, need_weights=False)[0])
            h = self.tcn(w.transpose(1, 2))                       # (batch, d_model, window_len)
            outputs.append(h[:, :, -1])                           # last time step
        out = self.head(torch.stack(outputs).mean(dim=0))
        if self.skip is not None:
            out = out + self.skip(z.flatten(1))
        return out


class TSceptionATCNet(nn.Module):
    """TSception front end + ATCNet-style head."""

    def __init__(self, n_channels, n_samples, n_classes, sfreq=128, num_T=15, num_S=15,
                 cnn_dropout=0.5, d_model=32, n_heads=4, n_windows=3, dropout=0.3, skip=False):
        super().__init__()
        self.front = TSceptionFrontEnd(n_channels, sfreq, num_T, num_S, dropout=cnn_dropout)
        S, rows, n_tokens = feature_shape(self.front, n_channels, n_samples)
        self.head = ATCHead(S * rows, n_tokens, n_classes, d_model, n_heads, n_windows,
                            dropout=dropout, skip=skip)

    def forward(self, x):
        return self.head(self.front(x))


class EEGNetATCNet(nn.Module):
    """EEGNet front end (final pooling 1 x 2, i.e. 16 time steps) + ATCNet-style head."""

    def __init__(self, n_channels, n_samples, n_classes, sfreq=128, F1=8, D=2, F2=16,
                 cnn_dropout=0.5, pool2=2, d_model=32, n_heads=4, n_windows=3, dropout=0.3, skip=False):
        super().__init__()
        self.front = EEGNetFrontEnd(n_channels, sfreq, F1, D, F2, cnn_dropout, pool2)
        F, rows, n_tokens = feature_shape(self.front, n_channels, n_samples)
        self.head = ATCHead(F * rows, n_tokens, n_classes, d_model, n_heads, n_windows,
                            dropout=dropout, skip=skip)

    def forward(self, x):
        return self.head(self.front(x))
