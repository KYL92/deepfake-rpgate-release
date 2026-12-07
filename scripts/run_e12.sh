#!/usr/bin/env bash
# E1 (FF++ c40 cross-quality) for every Tier 1 / R0 C01 run, then E2 (test-time degradations) for the core B4 conditions.
# Xception runs (E3) are added with: scripts/run_e12.sh xception   (after scripts/run_e3.sh has finished).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
core() { for c in "$@"; do for s in 0 1 2; do if [ "$c" = C01 ]; then echo runs/R0_C01_FFc23_s$s; else echo runs/S1_${c}_FFc23_s$s; fi; done; done; }
if [ "${1:-b4}" = b4 ]; then
  $PY scripts/eval_robust.py $(core C01 C05 C02 C13 C17 C13L C14 C16 C23 C13IB C19) --sets FFc40-test FShc40-test --perturbs none
  $PY scripts/eval_robust.py $(core C13 C01 C16 C23 C02) --sets CDFv2-test FFc23-test --perturbs all
else
  $PY scripts/eval_robust.py runs/E3_*_FFc23_s[0-2] --sets FFc40-test FShc40-test --perturbs none
  $PY scripts/eval_robust.py runs/E3_*_FFc23_s[0-2] --sets CDFv2-test FFc23-test --perturbs all
fi
