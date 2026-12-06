"""Dataset loading.

Every loader returns ``(X, y, groups, sfreq)``:
    X       float32 array, shape (n_windows, n_channels, n_samples)
    y       int64 array of class labels, shape (n_windows,)
    groups  int64 array of subject ids, shape (n_windows,), used so that all
            windows from one subject end up on the same side of a train/test split
    sfreq   sampling rate of X in Hz

Supported datasets
------------------
physionet  EEG During Mental Arithmetic Tasks (PhysioNet, Zyma et al. 2019).
           Folder of SubjectXX_1.edf (rest) and SubjectXX_2.edf (task) files.
           Download: https://physionet.org/content/eegmat/1.0.0/
rest_task  Pre-processed 68-channel rest vs. task 1-second windows (.npy), provided
           by the lab during the internship. Not public. The file names match the
           PhysioNet recordings (36 subjects), so it appears to come from the same
           participants. Folder layout:
               <root>/rest-1s/SubjectXX_1.npy   <root>/task/SubjectXX_2.npy
nback      Pre-processed 62-channel n-back windows (.npy), provided by the lab.
           Not public. Folder layout:
               <root>/low/<subject>_<session>.npy   (likewise med/, high/)
synthetic  Random data with the same shape conventions, for testing the pipeline.
"""
import re
from pathlib import Path

import numpy as np


def load_dataset(name, data_dir=None, cache_dir="data_cache", window_s=1.0):
    """``window_s`` (window length in seconds) only applies to PhysioNet; the lab
    datasets were delivered as 1-second windows."""
    if name != "physionet" and window_s != 1.0:
        raise ValueError("--window-s is only supported for the physionet dataset")
    if name == "physionet":
        cache_name = name if window_s == 1.0 else f"{name}_{window_s:g}s"
        return _cached(cache_name, cache_dir, lambda: load_physionet(data_dir, window_s=window_s,
                                                                     overlap_s=window_s / 2))
    if name == "rest_task":
        # files are SubjectXX_1.npy (rest) and SubjectXX_2.npy (task): subject = part before "_"
        return load_class_folders(data_dir, {"rest-1s": 0, "task": 1},
                                  subject_of=lambda stem: stem.split("_")[0], sfreq=128)
    if name == "nback":
        return load_class_folders(data_dir, {"low": 0, "med": 1, "high": 2},
                                  subject_of=lambda stem: stem.split("_")[0], sfreq=128)
    if name == "synthetic":
        return load_synthetic()
    raise ValueError(f"Unknown dataset '{name}'")


# ---------------------------------------------------------------- PhysioNet

def load_physionet(edf_dir, sfreq=128, window_s=1.0, overlap_s=0.5):
    """Read the raw EDF files and cut them into overlapping 1-second windows.

    Pre-processing (same as the internship experiments): average reference,
    0.5-45 Hz band-pass, resample to 128 Hz, 1 s windows with 50% overlap.
    """
    import mne  # imported here so the other datasets don't need MNE

    files = sorted(Path(edf_dir).glob("*.edf"))
    if not files:
        raise FileNotFoundError(f"No .edf files found in {edf_dir}")

    X, y, groups = [], [], []
    for f in files:
        m = re.match(r"Subject(\d+)_([12])$", f.stem)
        if not m:
            continue
        subject, part = int(m.group(1)), int(m.group(2))
        raw = mne.io.read_raw_edf(f, preload=True, verbose="ERROR")
        raw.set_eeg_reference(verbose="ERROR")
        raw.filter(0.5, 45.0, verbose="ERROR")
        raw.resample(sfreq, verbose="ERROR")
        epochs = mne.make_fixed_length_epochs(raw, duration=window_s, overlap=overlap_s,
                                              preload=True, verbose="ERROR")
        data = epochs.get_data()[:, :, : int(sfreq * window_s)]
        X.append(data.astype(np.float32))
        y.append(np.full(len(data), part - 1))  # _1 = rest -> 0, _2 = task -> 1
        groups.append(np.full(len(data), subject))

    return np.concatenate(X), np.concatenate(y).astype(np.int64), \
        np.concatenate(groups).astype(np.int64), sfreq


def _cached(name, cache_dir, loader):
    """Reading 72 EDF files is slow, so keep the windowed arrays on disk."""
    path = Path(cache_dir) / f"{name}.npz"
    if path.exists():
        d = np.load(path)
        return d["X"], d["y"], d["groups"], int(d["sfreq"])
    X, y, groups, sfreq = loader()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X, y=y, groups=groups, sfreq=sfreq)
    return X, y, groups, sfreq


# ---------------------------------------------------------- lab .npy folders

def load_class_folders(root, class_dirs, subject_of, sfreq):
    """Load ``<root>/<class_dir>/*.npy``; each file holds one subject's windows.

    Memory-friendly: file shapes are read first (memory-mapped), then every file
    is copied straight into one preallocated float32 array, so the data is never
    held twice.
    """
    root = Path(root)
    entries = []  # (path, label, subject, n_windows, window_shape)
    for class_dir, label in class_dirs.items():
        files = sorted((root / class_dir).glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No .npy files in {root / class_dir}")
        for f in files:
            shape = np.load(f, mmap_mode="r").shape
            entries.append((f, label, subject_of(f.stem), shape[0], shape[1:]))

    window_shapes = {e[4] for e in entries}
    if len(window_shapes) != 1:
        raise ValueError(f"Files have different window shapes: {window_shapes}")
    n_total = sum(e[3] for e in entries)
    X = np.empty((n_total, *window_shapes.pop()), dtype=np.float32)
    y = np.empty(n_total, dtype=np.int64)
    subjects = []
    pos = 0
    for f, label, subject, n, _ in entries:
        X[pos:pos + n] = np.load(f, mmap_mode="r")
        y[pos:pos + n] = label
        subjects += [subject] * n
        pos += n

    ids = {s: i for i, s in enumerate(sorted(set(subjects)))}
    groups = np.array([ids[s] for s in subjects], dtype=np.int64)
    if len(ids) == len(entries):
        print("WARNING: every file was treated as a different subject. If the same "
              "subject appears in several class folders, give the files matching "
              "names so they are kept together in the train/test split.")
    return X, y, groups, sfreq


# ---------------------------------------------------------------- synthetic

def load_synthetic(n_subjects=10, windows_per_class=20, n_channels=21, n_samples=128,
                   n_classes=2, seed=0):
    rng = np.random.default_rng(seed)
    n = n_subjects * windows_per_class * n_classes
    X = rng.standard_normal((n, n_channels, n_samples)).astype(np.float32)
    y = np.tile(np.repeat(np.arange(n_classes), windows_per_class), n_subjects)
    groups = np.repeat(np.arange(n_subjects), windows_per_class * n_classes)
    return X, y.astype(np.int64), groups.astype(np.int64), 128


# ---------------------------------------------------------------- normalise

def euclidean_align(X, groups, shrink=1e-3):
    """Euclidean alignment (He & Wu, IEEE TBME 2019).

    For each subject, compute the mean spatial covariance R of their windows and
    transform every window as R^(-1/2) @ x. Afterwards each subject's average
    covariance is the identity, which removes much of the between-subject
    difference in scale and channel correlation. Uses no labels, so it can be
    applied to test subjects using only their own (unlabelled) recordings.

    ``shrink`` adds a small multiple of the identity to R, needed because
    average-referenced data has a rank-deficient covariance.

    Works in place on a float32 array, one subject at a time, to limit memory use.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    C = X.shape[1]
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        R = np.zeros((C, C))
        for start in range(0, len(idx), 2048):          # covariance in chunks, float64
            chunk = X[idx[start:start + 2048]].astype(np.float64)
            R += np.einsum("nct,ndt->cd", chunk, chunk)
        R /= len(idx) * X.shape[2]
        R += shrink * np.trace(R) / C * np.eye(C)
        vals, vecs = np.linalg.eigh(R)
        R_inv_sqrt = (vecs @ np.diag(vals ** -0.5) @ vecs.T).astype(np.float32)
        for start in range(0, len(idx), 2048):
            sel = idx[start:start + 2048]
            X[sel] = np.einsum("cd,ndt->nct", R_inv_sqrt, X[sel])
    return X


def standardize_windows(X, eps=1e-6):
    """z-score each channel of each window independently.

    Uses only the window itself, so no information leaks between train and test.
    It also puts PhysioNet data (stored in volts, ~1e-5) on a sensible scale.

    Works in place, in chunks, to limit memory use.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    for start in range(0, len(X), 4096):
        chunk = X[start:start + 4096]
        chunk -= chunk.mean(axis=-1, keepdims=True)
        chunk /= chunk.std(axis=-1, keepdims=True) + eps
    return X
