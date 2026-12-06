"""Train and evaluate a model with subject-wise cross-validation.

Example:
    python -m eegwl.train --model eegnet --dataset physionet --data-dir path/to/eegmat

Evaluation protocol
-------------------
Windows are split with GroupKFold on subject id, so every test fold contains
only subjects the model never saw during training. Windows overlap by 50%, so
a random window-level split would put almost-identical windows in both train
and test and overstate accuracy.

Inside each training fold a few subjects (--val-frac) are held out as a
validation set. The weights from the epoch with the lowest validation loss
(after at least --min-epochs) are the ones evaluated on the test subjects, and
training stops after --patience epochs without improvement. The test subjects
are never used for any training decision. When comparing model variants, use
the mean validation score in the summary, not the test score.

Euclidean alignment is applied per subject by default (see eegwl/data.py);
--no-align switches it off.

Against overfitting the trainer also uses AdamW weight decay, label smoothing
and data augmentation on training windows (Gaussian noise, amplitude scaling,
time shift, channel dropout). Each can be switched off from the command line.

Classes are imbalanced in PhysioNet (rest recordings are ~3x longer than task
recordings), so the loss is weighted by inverse class frequency and balanced
accuracy (chance = 1/n_classes) is the main metric. Plain accuracy is reported
next to the accuracy of always predicting the majority class.

Results (per-fold and mean +/- std balanced accuracy, macro-F1 and accuracy)
are printed and saved to results/<dataset>_<model>[_<tag>].json.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader, Subset, TensorDataset

from .data import euclidean_align, load_dataset, standardize_windows
from .models import MODELS, apply_max_norm, build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment(x, noise=0.1, scale=0.1, max_shift=16, channel_drop=0.1):
    """Random, label-preserving changes to a batch of z-scored windows (B, C, T)."""
    B, C, _ = x.shape
    # amplitude scaling per window, e.g. 0.9-1.1
    x = x * (1 + scale * (2 * torch.rand(B, 1, 1, device=x.device) - 1))
    # small time shift (circular), same shift for all channels of a window
    if max_shift:
        shifts = torch.randint(-max_shift, max_shift + 1, (B,)).tolist()
        x = torch.stack([torch.roll(xi, s, dims=-1) for xi, s in zip(x, shifts)])
    # Gaussian noise
    x = x + noise * torch.randn_like(x)
    # zero out random channels
    if channel_drop:
        x = x * (torch.rand(B, C, 1, device=x.device) > channel_drop)
    return x


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Mean loss and predictions over a loader."""
    model.eval()
    total, n, preds = 0.0, 0, []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total += criterion(logits, yb).item() * len(yb)
        n += len(yb)
        preds.append(logits.argmax(1).cpu().numpy())
    return total / n, np.concatenate(preds)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return np.concatenate([model(xb.to(device)).argmax(1).cpu().numpy() for xb, _ in loader])


# For --pretrain-front: the plain CNN whose front end each hybrid reuses.
FRONT_BASELINE = {
    "st_transnet": "tsception",
    "tsception_atcnet": "tsception",
    "eegnet_transformer": "eegnet",
    "eegnet_atcnet": "eegnet",
}


def train_one_fold(model, train_loader, val_loader, y_val, device, args, class_weights=None,
                   front_lr_scale=None):
    """Train with early stopping on validation loss. If ``front_lr_scale`` is given,
    the parameters of ``model.front`` use ``lr * front_lr_scale`` (fine-tuning a
    pre-trained front end) and the rest of the model uses ``lr``."""
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss(weight=class_weights)
    if front_lr_scale is None:
        params = model.parameters()
    else:
        front_ids = {id(p) for p in model.front.parameters()}
        params = [
            {"params": list(model.front.parameters()), "lr": args.lr * front_lr_scale},
            {"params": [p for p in model.parameters() if id(p) not in front_ids]},
        ]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_loss, best_score, best_epoch, best_state = float("inf"), 0.0, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            if not args.no_augment:
                xb = augment(xb)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            apply_max_norm(model)

            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += len(yb)
        scheduler.step()

        val_loss, val_pred = evaluate(model, val_loader, val_criterion, device)
        val_score = balanced_accuracy_score(y_val, val_pred)
        if epoch >= args.min_epochs and val_loss < best_loss:
            best_loss, best_score, best_epoch = val_loss, val_score, epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 10 == 0:
            print(f"    epoch {epoch:3d}  loss {total_loss / seen:.4f}  train acc {correct / seen:.4f}  "
                  f"val loss {val_loss:.4f}  val bal-acc {val_score:.4f}  (best epoch {best_epoch})")
        if epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
            print(f"    early stop at epoch {epoch}; best validation epoch {best_epoch}")
            break

    model.load_state_dict(best_state)
    return best_epoch, best_score


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--dataset", required=True, choices=["physionet", "rest_task", "nback", "synthetic"])
    p.add_argument("--data-dir", help="dataset folder (see eegwl/data.py for the layout)")
    p.add_argument("--window-s", type=float, default=None,
                   help="window length in seconds with 50%% overlap; physionet only, default 4 "
                        "(the lab datasets come as fixed 1-second windows)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=100, help="maximum epochs (early stopping may end sooner)")
    p.add_argument("--patience", type=int, default=20, help="epochs without validation improvement before stopping")
    p.add_argument("--min-epochs", type=int, default=10, help="earliest epoch that can be chosen as best")
    p.add_argument("--val-frac", type=float, default=0.2, help="fraction of training subjects used for validation")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--no-augment", action="store_true", help="switch off data augmentation")
    p.add_argument("--pretrain-front", action="store_true",
                   help="hybrids only: first train the plain CNN (EEGNet or TSception) on the same "
                        "training subjects, copy its front end into the hybrid, then fine-tune")
    p.add_argument("--front-lr-scale", type=float, default=0.1,
                   help="learning-rate multiplier for the pre-trained front end (with --pretrain-front)")
    p.add_argument("--no-class-weights", action="store_true",
                   help="use an unweighted loss (by default classes are weighted by inverse frequency)")
    p.add_argument("--no-standardize", action="store_true", help="skip per-window z-scoring")
    p.add_argument("--no-align", action="store_true",
                   help="skip Euclidean alignment (by default each subject is aligned before z-scoring)")
    p.add_argument("--align", action="store_true", help=argparse.SUPPRESS)  # kept for old commands; now default
    p.add_argument("--model-kwargs", default="{}",
                   help='JSON of extra model settings, e.g. \'{"d_model": 64, "n_layers": 2}\'')
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="", help="suffix for the results file name, e.g. 'noaug'")
    p.add_argument("--out-dir", default="results")
    args = p.parse_args(argv)

    if args.dataset != "synthetic" and not args.data_dir:
        p.error("--data-dir is required for this dataset")
    if args.pretrain_front and args.model not in FRONT_BASELINE:
        p.error(f"--pretrain-front works with: {', '.join(FRONT_BASELINE)}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    model_kwargs = json.loads(args.model_kwargs)
    if args.window_s is None:
        args.window_s = 4.0 if args.dataset == "physionet" else 1.0
    X, y, groups, sfreq = load_dataset(args.dataset, args.data_dir, window_s=args.window_s)
    if not args.no_align:
        X = euclidean_align(X, groups)
    if not args.no_standardize:
        X = standardize_windows(X)
    n_classes = int(y.max()) + 1
    print(f"data: {X.shape[0]} windows, {X.shape[1]} channels, {X.shape[2]} samples @ {sfreq} Hz, "
          f"{n_classes} classes, {len(np.unique(groups))} subjects")

    X_t, y_t = torch.from_numpy(X), torch.from_numpy(y)   # shares memory with X, no copy
    full = TensorDataset(X_t, y_t)
    name = f"{args.dataset}_{args.model}" + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out_dir) / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    # Resume: finished folds are saved to a .partial.json file after each fold, so an
    # interrupted run restarted with the same command skips the folds already done.
    partial = out.with_suffix(".partial.json")
    folds, n_params = [], None
    if partial.exists():
        saved = json.loads(partial.read_text())
        if saved["config"] == vars(args):
            folds, n_params = saved["folds"], saved["n_parameters"]
            print(f"resuming: folds {[f['fold'] for f in folds]} already done (from {partial})")
        else:
            print(f"ignoring {partial}: it was made with different settings")
    done = {f["fold"] for f in folds}

    start = time.time()
    for fold, (tr_all, te) in enumerate(GroupKFold(n_splits=args.folds).split(X, y, groups), 1):
        if fold in done:
            continue
        # split the training subjects again: most for training, a few for validation
        inner = GroupShuffleSplit(n_splits=1, test_size=args.val_frac, random_state=args.seed + fold)
        tr_idx, va_idx = next(inner.split(tr_all, y[tr_all], groups[tr_all]))
        tr, va = tr_all[tr_idx], tr_all[va_idx]
        print(f"fold {fold}/{args.folds}: {len(np.unique(groups[tr]))} train / "
              f"{len(np.unique(groups[va]))} validation / {len(np.unique(groups[te]))} test subjects")

        set_seed(args.seed + fold)
        model = build_model(args.model, X.shape[1], X.shape[2], n_classes, sfreq, **model_kwargs).to(device)
        # Subset indexes into the full array instead of copying each split
        train_loader = DataLoader(Subset(full, tr), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(Subset(full, va), batch_size=256)
        test_loader = DataLoader(Subset(full, te), batch_size=256)

        weights = None
        if not args.no_class_weights:
            # inverse-frequency weights from the training subjects only
            counts = np.bincount(y[tr], minlength=n_classes)
            weights = torch.tensor(len(tr) / (n_classes * np.maximum(counts, 1)),
                                   dtype=torch.float32, device=device)

        front_lr_scale = None
        if args.pretrain_front:
            base_name = FRONT_BASELINE[args.model]
            print(f"  stage 1: pre-training {base_name} front end")
            set_seed(args.seed + fold)
            base = build_model(base_name, X.shape[1], X.shape[2], n_classes, sfreq).to(device)
            train_one_fold(base, train_loader, val_loader, y[va], device, args, weights)
            model.front.load_state_dict(base.front.state_dict())
            front_lr_scale = args.front_lr_scale
            del base
            print(f"  stage 2: fine-tuning {args.model}")
        best_epoch, val_score = train_one_fold(model, train_loader, val_loader, y[va], device, args,
                                               weights, front_lr_scale)
        pred = predict(model, test_loader, device)
        result = {
            "fold": fold,
            "test_subjects": sorted(int(g) for g in np.unique(groups[te])),
            "best_epoch": best_epoch,
            "val_balanced_accuracy": float(val_score),
            "majority_baseline_accuracy": float(np.bincount(y[te]).max() / len(te)),
            "accuracy": accuracy_score(y[te], pred),
            "balanced_accuracy": balanced_accuracy_score(y[te], pred),
            "macro_f1": f1_score(y[te], pred, average="macro"),
        }
        folds.append(result)
        n_params = sum(p.numel() for p in model.parameters())
        partial.write_text(json.dumps({"config": vars(args), "n_parameters": n_params, "folds": folds}, indent=2))
        print(f"  -> test acc {result['accuracy']:.4f} (always-majority: "
              f"{result['majority_baseline_accuracy']:.4f})  balanced acc {result['balanced_accuracy']:.4f}  "
              f"macro-F1 {result['macro_f1']:.4f}")

    metrics = ("val_balanced_accuracy", "balanced_accuracy", "macro_f1", "accuracy",
               "majority_baseline_accuracy")
    summary = {m: {"mean": float(np.mean([f[m] for f in folds])), "std": float(np.std([f[m] for f in folds]))}
               for m in metrics}
    folds.sort(key=lambda f: f["fold"])
    print(f"model parameters: {n_params:,}")
    report = {"model": args.model, "dataset": args.dataset, "n_parameters": n_params,
              "config": vars(args), "summary": summary, "folds": folds,
              "minutes": round((time.time() - start) / 60, 1)}

    out.write_text(json.dumps(report, indent=2))
    partial.unlink(missing_ok=True)
    print("\nsummary (mean +/- std over folds):")
    for m, s in summary.items():
        print(f"  {m:26s} {s['mean']:.4f} +/- {s['std']:.4f}")
    print(f"best epochs: {[f['best_epoch'] for f in folds]}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
