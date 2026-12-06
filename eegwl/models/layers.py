"""Small building blocks shared by several models."""
import torch
import torch.nn as nn


class Conv2dMaxNorm(nn.Conv2d):
    """Conv2d whose per-filter weight norm is capped at ``max_norm``.

    The cap is applied by :func:`apply_max_norm` after every optimiser step,
    which is how EEGNet constrains its depthwise (spatial) filters.
    """

    def __init__(self, *args, max_norm=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm


class LinearMaxNorm(nn.Linear):
    """Linear layer whose per-unit weight norm is capped at ``max_norm``."""

    def __init__(self, *args, max_norm=0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm


@torch.no_grad()
def apply_max_norm(model: nn.Module) -> None:
    """Renormalise the weights of every max-norm layer in ``model``."""
    for module in model.modules():
        max_norm = getattr(module, "max_norm", None)
        if max_norm is not None and isinstance(module, (nn.Conv2d, nn.Linear)):
            module.weight.data = torch.renorm(module.weight.data, p=2, dim=0, maxnorm=max_norm)


def to_4d(x: torch.Tensor) -> torch.Tensor:
    """(batch, channels, time) -> (batch, 1, channels, time)."""
    return x.unsqueeze(1) if x.dim() == 3 else x


def feature_shape(front_end: nn.Module, n_channels: int, n_samples: int) -> tuple:
    """Output shape (without batch) of ``front_end`` for one input window."""
    was_training = front_end.training
    front_end.eval()
    with torch.no_grad():
        shape = tuple(front_end(torch.zeros(1, n_channels, n_samples)).shape[1:])
    front_end.train(was_training)
    return shape
