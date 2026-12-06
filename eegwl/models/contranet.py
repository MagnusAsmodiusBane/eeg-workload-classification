"""ConTraNet: convolution + Transformer over temporal patches.

Reference:
    O. Ali et al., "ConTraNet: A hybrid network for improving the classification
    of EEG and EMG signals with limited training data", Computers in Biology and
    Medicine, 2024.

Structure used here (input: batch x 1 x channels x time):

    Conv block   temporal conv (1 x fs/2) -> BN -> depthwise spatial conv
                 (channels x 1) -> BN -> ELU -> avg-pool (1 x 8) -> dropout
                 A 1-second window at 128 Hz gives 16 time steps.
    Patches      overlapping temporal patches (length 2, step 1) -> 15 patches,
                 each holding all feature maps for those 2 time steps
    Transformer  patch embedding + positional embedding -> encoder -> average
                 over patches -> linear

The original internship version sized the temporal kernel for 500 Hz data,
which left a single time step after pooling; this version derives the kernel
from the actual sampling rate so the 15 patches exist as intended.
"""
import torch.nn as nn

from .layers import Conv2dMaxNorm, feature_shape, to_4d
from .transformer import TokenTransformer


class ConTraNetConv(nn.Module):
    """(batch, channels, time) -> (batch, F1*D, patch_len, n_patches)"""

    def __init__(self, n_channels, sfreq=128, F1=8, D=2, pool=8, dropout=0.5,
                 patch_len=2, patch_step=1):
        super().__init__()
        k = sfreq // 2
        self.conv = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.BatchNorm2d(F1),
            Conv2dMaxNorm(F1, F1 * D, (n_channels, 1), groups=F1, bias=False, max_norm=1.0),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, pool)),
            nn.Dropout(dropout),
        )
        self.patch_len, self.patch_step = patch_len, patch_step

    def forward(self, x):
        z = self.conv(to_4d(x)).squeeze(2)                         # (batch, F, time)
        patches = z.unfold(-1, self.patch_len, self.patch_step)    # (batch, F, n_patches, patch_len)
        return patches.permute(0, 1, 3, 2)                         # (batch, F, patch_len, n_patches)


class ConTraNet(nn.Module):
    def __init__(self, n_channels, n_samples, n_classes, sfreq=128, F1=8, D=2, pool=8,
                 cnn_dropout=0.5, patch_len=2, patch_step=1,
                 d_model=32, n_heads=4, n_layers=1, dropout=0.3, skip=False):
        super().__init__()
        self.front = ConTraNetConv(n_channels, sfreq, F1, D, pool, cnn_dropout, patch_len, patch_step)
        F, plen, n_patches = feature_shape(self.front, n_channels, n_samples)
        self.transformer = TokenTransformer(F * plen, n_patches, n_classes,
                                            d_model, n_heads, n_layers, dropout, skip)

    def forward(self, x):
        return self.transformer(self.front(x))
