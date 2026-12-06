"""Print one table of every results/*.json file, sorted by validation score.

    python scripts/summarize_results.py
"""
import json
from pathlib import Path

rows = []
for f in sorted(Path("results").glob("*.json")):
    if f.name.endswith(".partial.json"):  # unfinished runs
        continue
    r = json.loads(f.read_text())
    s = r["summary"]
    val = s.get("val_balanced_accuracy", {}).get("mean", float("nan"))
    rows.append((val, f.stem, s["balanced_accuracy"], s["macro_f1"], s["accuracy"], r.get("n_parameters", 0)))

print(f"{'run':45s} {'val bal':>8s} {'test bal':>15s} {'macro-F1':>15s} {'accuracy':>15s} {'params':>9s}")
for val, name, bal, f1, acc, n in sorted(rows, key=lambda r: -r[0] if r[0] == r[0] else 1):
    fmt = lambda m: f"{100 * m['mean']:5.1f} +/- {100 * m['std']:4.1f}"
    print(f"{name:45s} {100 * val:8.1f} {fmt(bal):>15s} {fmt(f1):>15s} {fmt(acc):>15s} {n:>9,}")
