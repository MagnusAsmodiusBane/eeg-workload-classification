"""Model registry: ``build_model("eegnet", ...)`` returns a ready model.

Every model takes input of shape (batch, channels, time) and returns raw logits
of shape (batch, n_classes). Softmax is left to the loss function.
"""
from .atcnet import EEGNetATCNet, TSceptionATCNet
from .contranet import ConTraNet
from .eegnet import EEGNet, EEGNetTransformer
from .layers import apply_max_norm
from .tsception import STTransNet, TSception

MODELS = {
    "eegnet": EEGNet,
    "tsception": TSception,
    "st_transnet": STTransNet,
    "eegnet_transformer": EEGNetTransformer,
    "tsception_atcnet": TSceptionATCNet,
    "eegnet_atcnet": EEGNetATCNet,
    "contranet": ConTraNet,
}


def build_model(name, n_channels, n_samples, n_classes, sfreq=128, **kwargs):
    """Extra keyword arguments (e.g. d_model=64) are passed to the model class."""
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {', '.join(sorted(MODELS))}")
    return MODELS[name](n_channels=n_channels, n_samples=n_samples,
                        n_classes=n_classes, sfreq=sfreq, **kwargs)


__all__ = ["MODELS", "build_model", "apply_max_norm"]
