#!/usr/bin/env bash
# run27.sh: the deployed qwen3.5:27b through Ollama, same harness and workloads as the run of
# record. The model does not fit the 12 GB card (Ollama splits it about 46% CPU / 54% GPU), so
# it is slow and points are long: 480 s measured, not 60 s. CPU load is recorded next to the
# GPU samples because the CPU does about half the work.
set -uo pipefail
cd "$(dirname "$0")"
export OUT=results/record27 DURATION=480 WARMUP=30
OLLAMA=${OLLAMA:?set OLLAMA to the base URL of the deployed Ollama, e.g. http://host:11434}
MODEL=qwen3.5:27b
X='{"think":false,"reasoning_effort":"none"}'
mkdir -p "$OUT" logs
log() { echo "$(date +%F\ %T) $*" | tee -a logs/run27.log; }

log "waiting for Ollama"
for _ in $(seq 1 80); do curl -sf -m 5 "$OLLAMA/api/tags" >/dev/null && break; sleep 15; done
curl -sf -m 5 "$OLLAMA/api/tags" >/dev/null || { log "Ollama not reachable; giving up"; exit 1; }
log "uptime since $(uptime -s); other heavy processes: $(pgrep -l -x 'restic|dockerd-build|apt' | tr '\n' ' ')"

# Load the model before the first measured point (about 40 s from cold).
curl -s -m 600 "$OLLAMA/api/generate" -d "{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"stream\":false,\"options\":{\"num_predict\":1}}" >/dev/null
kubectl -n ai exec deploy/ollama -- ollama ps | tee "$OUT/ollama-ps.txt" | tee -a logs/run27.log

vmstat -t 5 > "$OUT/ollama-27b-q4-vmstat.txt" &
vm=$!; trap 'kill $vm 2>/dev/null' EXIT

log "start ollama-27b-q4 concurrency 1, 3 repetitions"
CONC="1" REPS=3 ./sweep.sh ollama-27b-q4 "$OLLAMA" "$MODEL" "$X" >> logs/run27.log 2>&1
mv "$OUT/ollama-27b-q4-gpu.csv" "$OUT/ollama-27b-q4-gpu-c1.csv"
log "start ollama-27b-q4 concurrency 2, 1 repetition (shows queueing; OLLAMA_NUM_PARALLEL=1)"
CONC="2" REPS=1 ./sweep.sh ollama-27b-q4 "$OLLAMA" "$MODEL" "$X" >> logs/run27.log 2>&1
mv "$OUT/ollama-27b-q4-gpu.csv" "$OUT/ollama-27b-q4-gpu-c2.csv"
kubectl -n ai exec deploy/ollama -- ollama ps >> "$OUT/ollama-ps.txt"
log "ALL DONE 27b"; ./report.sh "$OUT" | tee -a logs/run27.log
