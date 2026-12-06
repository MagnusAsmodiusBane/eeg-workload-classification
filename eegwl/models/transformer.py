"""Transformer head shared by the CNN-Transformer hybrids."""
import torch
import torch.nn as nn


class TokenTransformer(nn.Module):
    """Classify a CNN feature map with a Transformer encoder over its time steps.

    Input:  (batch, features, rows, time) feature map from a CNN front end.
    Each time step becomes one token (features x rows values), which is
    projected to ``d_model``, given a learned positional embedding, passed
    through a pre-norm Transformer encoder, averaged over tokens and classified.

    skip=True adds a CNN shortcut: a linear classifier on the flattened feature
    map whose logits are added to the Transformer's. The hybrid then starts from
    a plain CNN classifier and the attention only has to improve on it.
    """

    def __init__(self, in_dim, n_tokens, n_classes, d_model=32, n_heads=4, n_layers=1,
                 dropout=0.3, skip=False):
        super().__init__()
        self.skip = nn.Linear(in_dim * n_tokens, n_classes) if skip else None
        self.embed = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, z):
        tokens = z.flatten(1, 2).transpose(1, 2)    # (batch, time, features*rows)
        h = self.encoder(self.embed(tokens) + self.pos)
        out = self.head(self.norm(h.mean(dim=1)))   # average over tokens
        if self.skip is not None:
            out = out + self.skip(z.flatten(1))
        return out
