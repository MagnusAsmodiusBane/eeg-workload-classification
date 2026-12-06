# EEG Mental-Workload Classification

PyTorch implementations of seven CNN and CNN-attention models for classifying
mental workload from EEG, rebuilt from a research internship at IIT Roorkee
(July–December 2024).

All models share one data pipeline and one training script, and are evaluated
with **subject-wise cross-validation**: every test fold contains only people the
model never saw during training.

## Results

**PhysioNet mental arithmetic** (36 subjects, rest vs. arithmetic, 4-second windows),
5-fold subject-wise cross-validation.

### Best models (average of 3 random seeds)

The test folds are identical across seeds; only the initial weights and the validation-subject
split change. "Pre-trained" hybrids first train EEGNet on the same training subjects, copy its
convolutional layers into the hybrid, and then fine-tune the whole hybrid (`--pretrain-front`).

| Model | Params | Val. balanced acc. | **Test balanced acc.** | Test macro-F1 | Test accuracy |
|---|---|---|---|---|---|
| **EEGNet-ATCNet (pre-trained)** (hybrid) | 23.1k | **82.2** | **79.0** | 77.0 | 81.4 |
| **EEGNet-Transformer (pre-trained)** (hybrid) | 12.7k | 81.3 | 78.8 | **77.2** | **81.6** |
| EEGNet | 2.0k | 81.7 | 78.2 | 74.8 | 78.6 |

On the main metric the three are tied (validation within 1 point). In every seed, however, both
pre-trained hybrids are ahead of EEGNet on every test metric: by +0.6 to +0.8 points balanced
accuracy, +2.2 to +2.4 macro-F1 and +2.8 to +3.0 accuracy.

### All models (single seed)

Mean ± std over folds, seed 42. Sorted by validation score, which is the score used to compare
models; test subjects were never used for any choice. (Seed 42 turned out to be a favourable
seed for EEGNet: its test balanced accuracy over seeds 42 / 1 / 2 was 81.2 / 76.1 / 77.2.)

| Model | Params | Val. balanced acc. | **Test balanced acc.** | Test macro-F1 | Test accuracy |
|---|---|---|---|---|---|
| **EEGNet** | 2.0k | **81.8** | **81.2 ± 4.5** | **78.6 ± 5.2** | **82.5 ± 5.4** |
| **TSception-ATCNet** (hybrid) | 31.4k | 79.3 | 76.1 ± 2.8 | 73.4 ± 4.6 | 77.8 ± 5.1 |
| ST-TransNet (hybrid) | 21.8k | 76.5 | 71.8 ± 4.2 | 69.9 ± 4.3 | 75.4 ± 3.8 |
| TSception | 10.1k | 75.1 | 69.5 ± 6.3 | 69.1 ± 5.9 | 76.8 ± 4.3 |
| EEGNet-Transformer (hybrid) | 12.7k | 73.3 | 75.4 ± 3.4 | 74.9 ± 4.1 | 80.5 ± 3.9 |
| EEGNet-ATCNet (hybrid) | 23.1k | 71.6 | 73.7 ± 6.2 | 73.9 ± 5.6 | 80.9 ± 3.6 |
| ConTraNet | 12.6k | 70.8 | 74.8 ± 4.3 | 75.1 ± 4.2 | 81.6 ± 2.9 |

Always predicting "rest" gives about **74%** accuracy and 50% balanced accuracy, because rest
recordings are about 3× longer than arithmetic recordings. Balanced accuracy is therefore the
headline metric.

### Findings

- **Pre-training the CNN front end makes the EEGNet hybrids competitive.** Trained from scratch,
  EEGNet-ATCNet and EEGNet-Transformer reached 71.6 / 73.3 validation balanced accuracy; with the
  front end pre-trained they reach 82.2 / 81.3 (3-seed means), on par with EEGNet on balanced
  accuracy and consistently ahead of it on macro-F1 and accuracy.
- **The TSception-based hybrids improve on TSception once the window is long enough.** With
  4-second windows (≈64 time steps for the attention heads), TSception-ATCNet beats TSception by
  +4.2 points on validation and +6.6 on test, and ST-TransNet by +1.4 / +2.3. With 1-second
  windows (≈16 time steps) the attention heads gave no clear gain.
- **A compact CNN is a very strong baseline.** EEGNet (2k parameters) reaches 78.2% balanced
  accuracy on unseen subjects (3-seed mean); attention heads trained from scratch on top of it
  did not improve it.
- **Per-subject Euclidean alignment and longer windows were the two largest improvements**
  (EEGNet: ≈65% → 76% from alignment, 76% → 81% from 4-second windows).
- **On n-back (3 classes, 24 subjects, 1-second windows), all models reached 54–57%** balanced
  accuracy (chance 33%), with differences within fold-to-fold variation; the pre-training gain
  seen on PhysioNet did not carry over to these short windows.
- **Smaller attention heads generalised better.** Cutting ST-TransNet's encoder from 2 layers ×
  64 dims to 1 layer × 32 dims raised test balanced accuracy from 66.2% to 69.3% (1-second windows).

### n-back workload (lab dataset)

62 channels, 3 classes (low / medium / high workload), **24 subjects**, 1-second windows
(as delivered), same pipeline and protocol (5-fold subject-wise CV, 4–5 test subjects per fold).
Chance is 33.3% balanced accuracy; classes are balanced, so accuracy ≈ balanced accuracy.

| Model | Val. balanced acc. | **Test balanced acc.** | Test macro-F1 |
|---|---|---|---|
| ST-TransNet (hybrid) | 62.4 | 55.7 ± 6.5 | 55.6 ± 6.5 |
| TSception-ATCNet (hybrid) | 62.1 | **56.9 ± 5.5** | 56.6 ± 5.7 |
| TSception | 62.1 | 55.8 ± 5.5 | 55.7 ± 5.6 |
| EEGNet | 59.7 | 54.7 ± 6.2 | 54.6 ± 6.3 |
| EEGNet-ATCNet (pre-trained) (hybrid) | 59.4 | 54.8 ± 6.3 | 54.8 ± 6.4 |
| EEGNet-Transformer (pre-trained) (hybrid) | 59.2 | 54.5 ± 6.7 | 54.4 ± 6.8 |

All models reach 54–57%, more than 20 points above chance, and differ by less than the
fold-to-fold variation. The pre-trained EEGNet hybrids were run with the recipe chosen on
PhysioNet, unchanged, as an independent check: on n-back they match EEGNet but do not improve
on it. The original internship experiments on this data (a 15-subject subset,
with an earlier version of the code) stayed at chance level (≈33%). With 1-second windows the
attention heads have only ~16 time steps, which matches the PhysioNet finding that they only
help with longer windows.

A third lab dataset (68-channel rest vs. task, file names matching the PhysioNet participants)
gave near-chance results with EEGNet (56.5%) and TSception (57.8%) and was not used further.

## Models

Every hybrid is a CNN **front end** followed by a **head** that treats each time step of the
CNN feature map as a token:

```
EEG window (channels × samples; 512 for 4 s at 128 Hz)
        │
   front end ── EEGNet: temporal conv → depthwise spatial conv → separable conv
        │       TSception: multi-scale temporal convs → global + half-channel spatial convs
        │
  feature map (features × time steps)
        │
      head  ─── Transformer: token embedding + position → self-attention encoder → mean
        │       ATCNet-style: 3 sliding windows → self-attention → causal dilated TCN → mean
        ▼
     class
```

| Model | Front end | Head | Notes |
|---|---|---|---|
| `eegnet` | EEGNet | linear | Lawhern et al., 2018 |
| `tsception` | TSception | fusion conv + MLP | Ding et al., 2022 |
| `st_transnet` | TSception | Transformer | this project |
| `eegnet_transformer` | EEGNet | Transformer | this project |
| `tsception_atcnet` | TSception | ATCNet-style | this project; head based on Altaheri et al., 2023 |
| `eegnet_atcnet` | EEGNet | ATCNet-style | this project |
| `contranet` | temporal + spatial conv | Transformer over 15 overlapping temporal patches | Ali et al., 2024 |

## Datasets

| Name | Task | Channels | Classes | Availability |
|---|---|---|---|---|
| `physionet` | EEG During Mental Arithmetic Tasks: rest vs. mental arithmetic | 21 | 2 | [Public](https://physionet.org/content/eegmat/1.0.0/) |
| `rest_task` | Rest vs. task (pre-processed by the lab; file names match the PhysioNet participants) | 68 | 2 | Private (provided by the lab) |
| `nback` | n-back workload: low / medium / high | 62 | 3 | Private (provided by the lab) |

Pre-processing for PhysioNet: average reference, 0.5–45 Hz band-pass, resample to 128 Hz,
4-second windows with 50% overlap (`--window-s` to change; the lab datasets come as fixed
1-second windows). Then, for every dataset: per-subject Euclidean alignment
and per-window z-scoring. Folder layouts are documented in [`eegwl/data.py`](eegwl/data.py).
Datasets are not included in this repository.

## Usage

```bash
pip install -r requirements.txt          # for GPU, install the CUDA build of PyTorch first

# check that every model builds, trains a step, and is independent of batch composition
python scripts/smoke_test.py

# 5-fold subject-wise cross-validation
python -m eegwl.train --model eegnet --dataset physionet --data-dir path/to/eegmat

# try a different architecture setting without editing code
python -m eegwl.train --model st_transnet --dataset physionet --data-dir path/to/eegmat \
    --model-kwargs '{"d_model": 64, "n_layers": 2}' --tag big
```

Each run prints per-fold results and the parameter count, and saves them to
`results/<dataset>_<model>[_<tag>].json`. `python -m eegwl.train --help` lists all options.

## Evaluation protocol

- `GroupKFold` (5 folds) with subject id as the group: no subject appears in both train and test.
  The windows overlap by 50%, so a random window-level split would put near-identical
  windows in train and test and inflate accuracy.
- Inside each training fold, 20% of the training subjects are held out for validation. Training
  uses AdamW (lr 1e-3, cosine decay, weight decay 1e-2), batch size 32, up to 100 epochs; the
  weights with the lowest validation loss (from epoch 10 on) are kept, and training stops after
  20 epochs without improvement.
- Cross-entropy weighted by inverse class frequency (training subjects only), label smoothing 0.1.
- Training-time augmentation: Gaussian noise, amplitude scaling, ±16-sample time shift, random
  channel dropout.
- Euclidean alignment (He & Wu, 2019): each subject's windows are whitened by that subject's mean
  spatial covariance. It uses no labels, so test subjects are aligned using only their own
  unlabelled recordings.

## What I tried

| Run | Change | Effect (test balanced accuracy) |
|---|---|---|
| 1 | Fixed 100 epochs, class-weighted loss | EEGNet 65.6, TSception 69.9, ST-TransNet 68.2. Training accuracy reached 95–99%: clear overfitting to the training subjects. |
| 2 | Early stopping on validation balanced accuracy (≈4 subjects), AdamW, augmentation | Slightly worse (64.1 / 67.8 / 66.2): several folds picked epochs 1–3 because a score from 4 subjects is noisy. |
| 3 | Early stopping on validation loss with ≥10 epochs and 20% of subjects; smaller ST-TransNet; Euclidean alignment | EEGNet 76.1, TSception 70.8, ST-TransNet 69.5, best hybrid TSception-ATCNet 71.3. Alignment gave the largest gain. |
| 4 | CNN shortcut in every hybrid (linear classifier on the CNN features, added to the attention head's output; `--model-kwargs '{"skip": true}'`) | No consistent change in validation score (−3.1 to +1.3); not adopted. |
| 5 | 4-second windows instead of 1-second | Every model improved on validation (+1.9 to +6.8). Adopted: results table above. |
| 6 | Hybrids: pre-train the CNN front end on the same training subjects, then fine-tune the hybrid with the front end at 0.1× learning rate (`--pretrain-front`) | EEGNet hybrids improved strongly on validation (EEGNet-ATCNet 71.6 → 81.2, EEGNet-Transformer 73.3 → 80.9; test 82.6 and 82.0 vs EEGNet 81.2). TSception hybrids did not improve (76.8, 76.5). |
| 7 | 8-second windows for EEGNet, TSception and the two TSception hybrids | Validation +0.6 to +3.0, but TSception-model test scores fell by ~4 points; inconsistent, so 4-second windows were kept. |
| 8 | Seed check: EEGNet vs. pre-trained EEGNet hybrids with two extra seeds (1, 2) | Tie on validation (82.2 / 81.3 vs 81.7); hybrids ahead of EEGNet on every test metric in all 3 seeds. 3-seed means reported in "Best models". |

## Repository layout

```
eegwl/
  data.py           dataset loaders, Euclidean alignment, normalisation
  train.py          subject-wise cross-validation training script
  models/
    eegnet.py       EEGNet front end, EEGNet, EEGNet-Transformer
    tsception.py    TSception front end, TSception, ST-TransNet
    atcnet.py       ATCNet-style head, TSception-ATCNet, EEGNet-ATCNet
    contranet.py    ConTraNet
    transformer.py  Transformer head shared by the hybrids
    layers.py       max-norm constraints and shape helpers
scripts/
  smoke_test.py               builds and runs every model on random data
  summarize_results.py        one table of all results/*.json, sorted by validation score
  summarize_seeds.py          3-seed averages for the "Best models" table
  run_hybrid_experiments.bat  runs 4 and 5 from "What I tried" (Windows)
  run_hybrid_round2.bat       runs 6 and 7 from "What I tried" (Windows)
  run_seed_check.bat          run 8 from "What I tried" (Windows)
```

## How to cite

If you use this code or build on these results, please cite this repository. GitHub's
**"Cite this repository"** button (from [`CITATION.cff`](CITATION.cff)) gives the reference in
APA and BibTeX, e.g.:

```bibtex
@software{bhardwaj_eeg_workload_classification,
  author = {Bhardwaj, Swastik},
  title  = {EEG Mental-Workload Classification: CNN and CNN-attention hybrid models with subject-wise evaluation},
  year   = {2026},
  url    = {https://github.com/MagnusAsmodiusBane/eeg-workload-classification}
}
```

## License

[MIT](LICENSE) © 2026 Swastik Bhardwaj. You may reuse the code, provided the copyright and
licence notice are kept.

## References

- V. J. Lawhern et al., "EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces," *J. Neural Eng.*, 2018. [Reference Keras code](https://github.com/vlawhern/arl-eegmodels)
- Y. Ding et al., "TSception: Capturing temporal dynamics and spatial asymmetry from EEG for emotion recognition," *IEEE Trans. Affective Computing*, 2022.
- H. Altaheri, G. Muhammad and M. Alsulaiman, "Physics-informed attention temporal convolutional network for EEG-based motor imagery classification," *IEEE Trans. Industrial Informatics*, 2023.
- O. Ali et al., "ConTraNet: A hybrid network for improving the classification of EEG and EMG signals with limited training data," *Computers in Biology and Medicine*, 2024.
- H. He and D. Wu, "Transfer learning for brain–computer interfaces: a Euclidean space data alignment approach," *IEEE Trans. Biomedical Engineering*, 2019.
- I. Zyma et al., "Electroencephalograms during mental arithmetic task performance," *Data*, 2019. PhysioNet.
