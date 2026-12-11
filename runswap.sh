#!/usr/bin/env bash
# runswap.sh: post-migration re-measure. The deployed llama-swap (llama.cpp) with the same harness,
# workloads and point lengths as the run of record (9B: overnight.sh; 27B: run27.sh).
set -uo pipefail
cd "$(dirname "$0")"
SWAP=${SWAP:?set SWAP to the base URL of the deployed llama-swap, e.g. http://host:8080}
NOTHINK='{"chat_template_kwargs":{"enable_thinking":false}}'
mkdir -p logs
log() { echo "$(date +%F\ %T) $*" | tee -a logs/runswap.log; }
curl -sf -m 5 "$SWAP/v1/models" >/dev/null || { log "llama-swap not reachable"; exit 1; }
warm() { curl -s -m 900 "$SWAP/v1/chat/completions" -H 'content-type: application/json' \
  -d "{\"model\":\"$1\",\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" >/dev/null; }

if [ -z "${ONLY27:-}" ]; then  # ONLY27=1 re-runs just the 27B half
export OUT=results/swap REPS=3 DURATION=60 WARMUP=15
log "warm 9b"; warm qwen3.5-9b
log "start swap-9b-q4 (llama-swap as deployed: -np 8 -kvu -c 131072, reasoning off)"
CONC="1 2 4 8" ./sweep.sh swap-9b-q4 "$SWAP" qwen3.5-9b '{}' >> logs/runswap.log 2>&1
fi

export OUT=results/swap27 DURATION=480 WARMUP=30
mkdir -p "$OUT"
log "warm 27b"; warm qwen3.5-27b
vmstat -t 5 > "$OUT/swap-27b-q4-vmstat.txt" & vm=$!; trap 'kill $vm 2>/dev/null' EXIT
log "start swap-27b-q4 c1 x3"
CONC="1" REPS=3 ./sweep.sh swap-27b-q4 "$SWAP" qwen3.5-27b "$NOTHINK" >> logs/runswap.log 2>&1
mv "$OUT/swap-27b-q4-gpu.csv" "$OUT/swap-27b-q4-gpu-c1.csv"
log "start swap-27b-q4 c2 x1 (-np 1: shows queueing)"
CONC="2" REPS=1 ./sweep.sh swap-27b-q4 "$SWAP" qwen3.5-27b "$NOTHINK" >> logs/runswap.log 2>&1
mv "$OUT/swap-27b-q4-gpu.csv" "$OUT/swap-27b-q4-gpu-c2.csv"
log "ALL DONE"
