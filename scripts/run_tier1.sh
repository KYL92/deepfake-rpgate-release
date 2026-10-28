#!/usr/bin/env bash
# Tier 1 queue (design amendment 06 §5.2 run order): seed-0 batch of every S1′ condition first (fault discovery), then
# seeds 1 and 2, then LOMO (C13 and C1 alternating), then the conditional C19. One run at a time; finished runs are
# skipped (ckpt_best present, ckpt_last absent, perf.json present). C1 seeds 0-2 are the R0 runs (reused).
# Usage: scripts/run_tier1.sh [phase]   phase ∈ {safe, seed0, seeds12, lomo, c19, all}   (default all)
#   safe = runs unaffected by the gate/decay fault of 2026-10-18 (08): C05 x 3 seeds and the C01 LOMO runs (12)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUNS=runs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs "$RUNS"
COND_S1="C13 C14 C16 C23 C13L C17 C13IB C05 C02"   # S1′ Tier 1 per 07 §3 + 08 §6 (C13IB gate ablation replaces C09p; primary comparisons first)
LOMO="DF F2F FaceSwap NT"
run() {  # run_id, config, extra --set args...
  local id=$1 cfg=$2; shift 2
  if [ -f "$RUNS/$id/ckpt_best.pth" ] && [ ! -f "$RUNS/$id/ckpt_last.pth" ] && [ -f "$RUNS/$id/perf.json" ]; then
    echo "[T1] skip finished $id"; return 0; fi
  echo "[T1] start $id $(date '+%F %T')"
  for attempt in $(seq 1 12); do
    $PY -m src.train --config configs/base.yaml "$cfg" --run-id "$id" --runs-dir "$RUNS" --set run.stage=S1 "$@" >> "logs/$id.log" 2>&1 && break
    echo "[T1] $id attempt $attempt failed (exit $?), retrying in 10 min"; sleep 600
  done
  echo "[T1] end $id $(date '+%F %T')"
}
phase=${1:-all}
if [ "$phase" = safe ]; then
  for s in 0 1 2; do run "S1_C05_FFc23_s$s" configs/conditions/C05.yaml run.seed=$s; done
  for s in 0 1 2; do for h in $LOMO; do run "S5_C01_LOMO-${h}_s$s" configs/conditions/C01.yaml run.seed=$s data.holdout=$h run.stage=S5; done; done
fi
if [ "$phase" = seed0 ] || [ "$phase" = all ]; then
  for c in $COND_S1; do run "S1_${c}_FFc23_s0" "configs/conditions/$c.yaml" run.seed=0; done
fi
if [ "$phase" = seeds12 ] || [ "$phase" = all ]; then
  for s in 1 2; do for c in $COND_S1; do run "S1_${c}_FFc23_s$s" "configs/conditions/$c.yaml" run.seed=$s; done; done
fi
if [ "$phase" = lomo ] || [ "$phase" = all ]; then
  for s in 0 1 2; do for h in $LOMO; do
    run "S5_C13_LOMO-${h}_s$s" configs/conditions/C13.yaml run.seed=$s data.holdout=$h run.stage=S5
    run "S5_C01_LOMO-${h}_s$s" configs/conditions/C01.yaml run.seed=$s data.holdout=$h run.stage=S5
  done; done
fi
if [ "$phase" = c19 ] || [ "$phase" = all ]; then
  for s in 0 1 2; do run "S1_C19_FFc23_s$s" configs/conditions/C19.yaml run.seed=$s; done
fi
$PY scripts/update_budget.py 2>/dev/null | tee results/budget.md || true
