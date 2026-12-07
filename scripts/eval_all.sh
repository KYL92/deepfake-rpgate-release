#!/usr/bin/env bash
# Region-mechanism evaluations (06 §6.2) for every finished Tier 1 run, yielding to the training queue so that a run's
# start (needs 9.2 GB free) is never blocked: a pass starts only while a training process is up and holding its memory
# (or when no queue is running), never during a run's final evaluation. Idempotent: eval_regions.py reuses finished passes.
# Usage: scripts/eval_all.sh [run_glob ...]      default: runs/S1_* runs/S5_* runs/R0_C01_FFc23_s[0-2]
#        touch logs/eval_all.pause to pause between passes; log: logs/eval_regions.log
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p logs
yield_to_queue() {
  while :; do
    [ -f logs/eval_all.pause ] && { sleep 60; continue; }
    pid=$(pgrep -f "[s]rc.train" | head -1)
    if [ -z "$pid" ]; then
      pgrep -f "[r]un_tier1.sh" >/dev/null && { sleep 60; continue; }   # queue alive but between runs: let the next run allocate first
      return 0
    fi
    rid=$(ps -o args= -p "$pid" | sed -n 's/.*--run-id \([^ ]*\).*/\1/p')
    if [ -n "$rid" ] && grep -q "^\[eval 18\]\|^\[perf\]" "logs/$rid.log" 2>/dev/null; then sleep 60; continue; fi   # final evaluation phase
    mem=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p="$pid" '$1==p{print $2}')
    [ "${mem:-0}" -ge 4000 ] && return 0
    sleep 30
  done
}
finished() { [ -f "$1/perf.json" ] && [ -f "$1/ckpt_best.pth" ] && [ ! -f "$1/ckpt_last.pth" ]; }
if [ $# -gt 0 ]; then dirs=("$@"); else dirs=(runs/S1_* runs/S5_* runs/R0_C01_FFc23_s[0-2]); fi
for d in "${dirs[@]}"; do
  [ -d "$d" ] && finished "$d" || continue
  id=$(basename "$d"); cond=$(echo "$id" | cut -d_ -f2)
  for what in zk knockout swap; do
    yield_to_queue
    $PY scripts/eval_regions.py "$d" --what $what >> logs/eval_regions.log 2>&1 || echo "[eval_all] $id $what failed" >> logs/eval_regions.log
  done
  case "$cond" in
    C13|C01|C09p|C02)   # content interventions and CAM: RP-Gate, RGB baseline, and the HF-stream references (06 §6.2 "both C1 and C13")
      for reg in band eyes nose mouth skin; do
        yield_to_queue
        $PY scripts/eval_regions.py "$d" --what occlude --regions $reg --occ-modes blur >> logs/eval_regions.log 2>&1
      done
      yield_to_queue
      $PY scripts/eval_regions.py "$d" --what cam >> logs/eval_regions.log 2>&1 ;;
  esac
done
$PY scripts/collect_results.py >> logs/eval_regions.log 2>&1
echo "[eval_all] done $(date '+%F %T')" >> logs/eval_regions.log
