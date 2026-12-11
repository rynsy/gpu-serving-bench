#!/usr/bin/env bash
# sweep.sh <label> <url> <model> [extra-json]
# Runs both workloads across the concurrency list, REPS times each, and samples the GPU once a second.
# Env: CONC="1 2 4 8 16 32" REPS=3 DURATION=90 WARMUP=15 OUT=results
set -uo pipefail
export UV_OFFLINE=1  # runs must not depend on the network (the host's network link can drop)
label=$1 url=$2 model=$3 extra=${4:-'{}'}
CONC=${CONC:-"1 2 4 8 16 32"} REPS=${REPS:-3} DURATION=${DURATION:-90} WARMUP=${WARMUP:-15} OUT=${OUT:-results}
mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,nounits -l 1 > "$OUT/$label-gpu.csv" &
smi=$!; trap 'kill $smi 2>/dev/null' EXIT
for wl in chat triage; do
  for c in $CONC; do
    for rep in $(seq 1 "$REPS"); do
      # a fresh prompt range per repetition, identical across engines
      uv run -q --with httpx bench.py --url "$url" --model "$model" --workload "$wl" \
        --concurrency "$c" --duration "$DURATION" --warmup "$WARMUP" --extra "$extra" \
        --offset $((rep * 100000 + c * 1000)) --label "$label" \
        --out "$OUT/$label-$wl-c$c-r$rep.json" | tee -a "$OUT/$label-summary.jsonl"
    done
  done
done
