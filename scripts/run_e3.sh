#!/usr/bin/env bash
# E3 (14 §3): Xception backbone repeat of the core comparisons C01/C02/C13/C16/C23 x seeds 0-2 (15 runs), seed-0 batch
# first. Same recipe as Tier 1 on B4; only the RGB backbone changes (configs/conditions/*X.yaml). One run at a time;
# finished runs (perf.json present, ckpt_last absent) are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=runs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs "$RUNS"
run() {  # run_id, config, extra --set args...
  local id=$1 cfg=$2; shift 2
  if [ -f "$RUNS/$id/perf.json" ] && [ ! -f "$RUNS/$id/ckpt_last.pth" ]; then echo "[E3] skip finished $id"; return 0; fi
  echo "[E3] start $id $(date '+%F %T')"
  for attempt in $(seq 1 12); do
    $PY -m src.train --config configs/base.yaml "$cfg" --run-id "$id" --runs-dir "$RUNS" --set run.stage=E3 "$@" >> "logs/$id.log" 2>&1 && break
    echo "[E3] $id attempt $attempt failed (exit $?), retrying in 10 min"; sleep 600
  done
  echo "[E3] end $id $(date '+%F %T')"
}
for s in 0 1 2; do for c in C13X C01X C16X C23X C02X; do run "E3_${c}_FFc23_s$s" "configs/conditions/$c.yaml" run.seed=$s; done; done
