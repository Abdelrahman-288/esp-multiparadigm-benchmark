#!/usr/bin/env bash
# Grid queue: runs each grid as N parallel shards (grid_runner --shard i/N), waits for all shards,
# then moves to the next grid. register_run is lock-protected, so shards can share MANIFEST.json.
# Usage (from repo root): scripts/run_queue.sh [N_WORKERS] [grid ...]
set -u
N="${1:-3}"; shift || true
GRIDS="${*:-step3_tuned step5_s2_class_order step5_s3_domain step5_protocols}"
for g in $GRIDS; do
  echo "[$(date '+%F %T')] START $g ($N workers)"
  pids=()
  for ((i=0; i<N; i++)); do
    python -u src/continual/experiments/grid_runner.py --grid configs/continual/grids/$g.yaml --shard $i/$N \
      > results/logs/${g}_shard$i.log 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; rc=$?
    echo "[$(date '+%F %T')]   $g shard $i/$N exit $rc: $(grep 'Total:' results/logs/${g}_shard$i.log | tail -1)"
  done
  echo "[$(date '+%F %T')] END $g"
done
echo "[$(date '+%F %T')] QUEUE DONE"
