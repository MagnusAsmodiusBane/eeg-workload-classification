@echo off
REM Seed check: EEGNet vs the two pre-trained EEGNet hybrids, seeds 1 and 2
REM (seed 42 runs already exist). Test folds are identical across seeds; only the
REM initial weights and the validation-subject split change.
REM Finished runs are skipped and interrupted runs resume, so just rerun if it stops.
REM Usage (repo folder, conda env "eeg" active):
REM     scripts\run_seed_check.bat "C:\path\to\eeg-during-mental-arithmetic-tasks-1.0.0"

set DATA=%~1
if "%DATA%"=="" (
    echo Please give the PhysioNet data folder as the first argument.
    exit /b 1
)

for %%S in (1 2) do (
    if not exist results\physionet_eegnet_s%%S.json python -m eegwl.train --model eegnet --dataset physionet --data-dir "%DATA%" --seed %%S --tag s%%S
    if not exist results\physionet_eegnet_atcnet_pre_s%%S.json python -m eegwl.train --model eegnet_atcnet --dataset physionet --data-dir "%DATA%" --pretrain-front --seed %%S --tag pre_s%%S
    if not exist results\physionet_eegnet_transformer_pre_s%%S.json python -m eegwl.train --model eegnet_transformer --dataset physionet --data-dir "%DATA%" --pretrain-front --seed %%S --tag pre_s%%S
)

python scripts\summarize_seeds.py
