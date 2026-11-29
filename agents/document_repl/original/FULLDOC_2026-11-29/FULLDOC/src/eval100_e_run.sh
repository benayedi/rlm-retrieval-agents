#!/usr/bin/env bash
# 100-query verification of Design E (mixed-LM: gpt-5 root, gpt-5-mini sub-calls).
# Same seed-1337 sample as every other eval100 run; wall 1800 s to match them.
set -uo pipefail
cd /home/extstu_00/suprlm
PY=.venv/bin/python
$PY src/run_experiment.py --name eval100_E_cap10 --design B --workers 10 --max-searches 10 \
    --seed-context --compaction --max-timeout 1800 --save-trajectory 2>&1 | tail -n 5
$PY src/judge.py --run-dir runs/eval100_E_cap10 --expect data/prepared/sample_100_seed1337.json --workers 8 2>&1 | grep -vE "^\s*$"
$PY src/report.py --runs eval100_B_budget10 eval100_B_cap10 eval100_C_k30_cap10 eval100_E_cap10 2>&1 | tail -n 20
$PY src/budget.py | tail -n 3
echo "EVAL100_E_DONE"
