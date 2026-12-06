"""Quick check that every model builds, runs forward and backward, and gives the
right output shape for each dataset's input size. Runs on CPU in seconds.

    python scripts/smoke_test.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eegwl.models import MODELS, apply_max_norm, build_model  # noqa: E402

# (name, channels, samples, classes) for each dataset
SHAPES = [("physionet", 21, 128, 2), ("rest_task", 68, 128, 2), ("nback", 62, 128, 3)]

failed = False
for name in sorted(MODELS):
    for dataset, C, T, K in SHAPES:
        try:
            model = build_model(name, C, T, K)
            x, y = torch.randn(8, C, T), torch.randint(0, K, (8,))
            out = model(x)
            assert out.shape == (8, K), f"output shape {tuple(out.shape)}, expected (8, {K})"
            torch.nn.functional.cross_entropy(out, y).backward()
            apply_max_norm(model)
            model.eval()
            with torch.no_grad():  # a single sample must not depend on the rest of the batch
                assert torch.allclose(model(x[:1]), model(x)[:1], atol=1e-4), "output depends on batch"
            n = sum(p.numel() for p in model.parameters())
            print(f"OK    {name:20s} {dataset:10s} params={n:,}")
        except Exception as e:  # noqa: BLE001
            failed = True
            print(f"FAIL  {name:20s} {dataset:10s} {type(e).__name__}: {e}")

# Hybrids with the CNN shortcut, and every model on 4-second windows (512 samples).
HYBRIDS = ["st_transnet", "eegnet_transformer", "tsception_atcnet", "eegnet_atcnet", "contranet"]
extra = [(n, {"skip": True}, 128, "skip") for n in HYBRIDS] + [(n, {}, 512, "4s") for n in sorted(MODELS)]
for name, kwargs, T, label in extra:
    try:
        model = build_model(name, 21, T, 2, **kwargs)
        x, y = torch.randn(8, 21, T), torch.randint(0, 2, (8,))
        out = model(x)
        assert out.shape == (8, 2), f"output shape {tuple(out.shape)}"
        torch.nn.functional.cross_entropy(out, y).backward()
        model.eval()
        with torch.no_grad():
            assert torch.allclose(model(x[:1]), model(x)[:1], atol=1e-4), "output depends on batch"
        print(f"OK    {name:20s} {label:10s} params={sum(p.numel() for p in model.parameters()):,}")
    except Exception as e:  # noqa: BLE001
        failed = True
        print(f"FAIL  {name:20s} {label:10s} {type(e).__name__}: {e}")

sys.exit(1 if failed else 0)
