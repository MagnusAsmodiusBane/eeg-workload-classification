@echo off
REM Runs the hybrid-improvement experiments one after another.
REM Usage (from the repo folder, with the conda env active):
REM     scripts\run_hybrid_experiments.bat "C:\path\to\eeg-during-mental-arithmetic-tasks-1.0.0"
REM Results go to results\physionet_<model>_<tag>.json

set DATA=%~1
if "%DATA%"=="" (
    echo Please give the PhysioNet data folder as the first argument.
    exit /b 1
)

REM --- Experiment A: CNN shortcut, 1-second windows
for %%M in (st_transnet eegnet_transformer tsception_atcnet eegnet_atcnet contranet) do (
    python -m eegwl.train --model %%M --dataset physionet --data-dir "%DATA%" --model-kwargs "{\"skip\": true}" --tag skip
)

REM --- Experiment B: 4-second windows, all models except the 1-second baselines' duplicates
for %%M in (eegnet tsception st_transnet eegnet_transformer tsception_atcnet eegnet_atcnet contranet) do (
    python -m eegwl.train --model %%M --dataset physionet --data-dir "%DATA%" --window-s 4 --tag 4s
)

python scripts\summarize_results.py
