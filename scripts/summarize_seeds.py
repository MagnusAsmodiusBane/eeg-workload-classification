"""Average the seed-check runs: seed 42 (no seed tag) plus seeds 1 and 2.

    python scripts/summarize_seeds.py
"""
import json
from pathlib import Path

import numpy as np

RUNS = {
    "EEGNet": ["physionet_eegnet_4s", "physionet_eegnet_s1", "physionet_eegnet_s2"],
    "EEGNet-ATCNet (pre-trained)": ["physionet_eegnet_atcnet_pre", "physionet_eegnet_atcnet_pre_s1",
                                    "physionet_eegnet_atcnet_pre_s2"],
    "EEGNet-Transformer (pre-trained)": ["physionet_eegnet_transformer_pre",
                                         "physionet_eegnet_transformer_pre_s1",
                                         "physionet_eegnet_transformer_pre_s2"],
}
METRICS = ["val_balanced_accuracy", "balanced_accuracy", "macro_f1", "accuracy"]

print(f"{'model':34s} {'seeds':>5s} " + " ".join(f"{m:>22s}" for m in METRICS))
for label, names in RUNS.items():
    found = [Path("results") / f"{n}.json" for n in names if (Path("results") / f"{n}.json").exists()]
    if not found:
        print(f"{label:34s}     0  (no results yet)")
        continue
    vals = {m: [json.loads(f.read_text())["summary"][m]["mean"] for f in found] for m in METRICS}
    cells = [f"{100 * np.mean(v):5.1f} (seeds {' '.join(f'{100 * x:.1f}' for x in v)})" for v in vals.values()]
    print(f"{label:34s} {len(found):5d} " + " ".join(f"{c:>22s}" for c in cells))
