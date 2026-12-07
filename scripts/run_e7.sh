#!/usr/bin/env bash
# E7 (14 §3): C01A (RGB + dense auxiliary head) x seeds 0-2 on B4, queued after the E3 Xception runs; then E1/E2 evaluation
# of these runs and of the E3 runs.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f scripts/run_e3.sh > /dev/null; do sleep 300; done
for s in 0 1 2; do
  id=S1_C01A_FFc23_s$s
  if [ -f runs/$id/perf.json ] && [ ! -f runs/$id/ckpt_last.pth ]; then continue; fi
  echo "[E7] start $id $(date '+%F %T')"
  $PY -m src.train --config configs/base.yaml configs/conditions/C01A.yaml --run-id $id --runs-dir runs --set run.stage=E7 run.seed=$s >> logs/$id.log 2>&1
  echo "[E7] end $id $(date '+%F %T')"
done
while pgrep -f "scripts/run_e12.sh b4" > /dev/null; do sleep 300; done
scripts/run_e12.sh xception
$PY scripts/eval_robust.py runs/S1_C01A_FFc23_s[0-2] --sets FFc40-test FShc40-test --perturbs none
$PY scripts/eval_robust.py runs/S1_C01A_FFc23_s[0-2] --sets CDFv2-test FFc23-test --perturbs all
