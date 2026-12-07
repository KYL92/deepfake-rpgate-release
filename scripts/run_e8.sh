#!/usr/bin/env bash
# E8 (14 §3): backbone panel. C01A on Xception (C01AX) and the core conditions C01 / C01A / C13 / C23 on two further
# DeepfakeBench-family backbones, ResNet-50 (*R50, CNN-Aug backbone) and ConvNeXt-T (*CNX), x seeds 0-2 (27 runs),
# seed-0 batch first; then FF++ c40 / FaceShifter c40 evaluation of every E8 run. Same recipe as Tier 1.
# One run at a time; finished runs (perf.json present, ckpt_last absent) are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=runs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs "$RUNS"
run() {  # run_id, config, extra --set args...
  local id=$1 cfg=$2; shift 2
  if [ -f "$RUNS/$id/perf.json" ] && [ ! -f "$RUNS/$id/ckpt_last.pth" ]; then echo "[E8] skip finished $id"; return 0; fi
  echo "[E8] start $id $(date '+%F %T')"
  for attempt in $(seq 1 12); do
    $PY -m src.train --config configs/base.yaml "$cfg" --run-id "$id" --runs-dir "$RUNS" --set run.stage=E8 "$@" >> "logs/$id.log" 2>&1 && break
    echo "[E8] $id attempt $attempt failed (exit $?), retrying in 10 min"; sleep 600
  done
  echo "[E8] end $id $(date '+%F %T')"
}
CONDS="C01AX C13R50 C01R50 C01AR50 C23R50 C13CNX C01CNX C01ACNX C23CNX"
for s in 0 1 2; do for c in $CONDS; do run "E8_${c}_FFc23_s$s" "configs/conditions/$c.yaml" run.seed=$s; done; done
$PY scripts/eval_robust.py runs/E8_*_FFc23_s[0-2] --sets FFc40-test FShc40-test --perturbs none
echo "[E8] all done $(date '+%F %T')"
