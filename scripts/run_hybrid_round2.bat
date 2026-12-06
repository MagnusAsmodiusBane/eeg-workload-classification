@echo off
REM Round 2 of the hybrid experiments (PhysioNet). Runs that already have a results file are
REM skipped, and an interrupted run resumes from its last finished fold, so if this script
REM stops for any reason, just run it again.
REM Usage (repo folder, conda env "eeg" active):
REM     scripts\run_hybrid_round2.bat "C:\path\to\eeg-during-mental-arithmetic-tasks-1.0.0"

set DATA=%~1
if "%DATA%"=="" (
    echo Please give the PhysioNet data folder as the first argument.
    exit /b 1
)

REM --- A: pre-trained CNN front end, then fine-tune the hybrid (4-second windows)
for %%M in (tsception_atcnet st_transnet eegnet_transformer eegnet_atcnet) do (
    if not exist results\physionet_%%M_pre.json python -m eegwl.train --model %%M --dataset physionet --data-dir "%DATA%" --pretrain-front --tag pre
)

REM --- B: 8-second windows (baselines included for a fair comparison)
for %%M in (eegnet tsception tsception_atcnet st_transnet) do (
    if not exist results\physionet_%%M_8s.json python -m eegwl.train --model %%M --dataset physionet --data-dir "%DATA%" --window-s 8 --tag 8s
)

python scripts\summarize_results.py
