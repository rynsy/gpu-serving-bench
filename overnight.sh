#!/usr/bin/env bash
# overnight.sh: the run of record. Waits until START (default 02:05, a quiet hour
# on the host), takes Ollama off the GPU, runs every configuration with the full
# protocol, then puts Ollama back and measures it as deployed. Ollama is restored on any exit.
set -uo pipefail
cd "$(dirname "$0")"
START=${START:-02:05}
export OUT=results/record REPS=3 DURATION=60 WARMUP=15
X='{"chat_template_kwargs":{"enable_thinking":false},"ignore_eos":true}'
OLLAMA=${OLLAMA:?set OLLAMA to the base URL of the deployed Ollama, e.g. http://host:11434}
log() { echo "$(date +%F\ %T) $*" | tee -a logs/overnight.log; }

now=$(date +%s); at=$(date -d "$START" +%s); (( at <= now )) && at=$(date -d "tomorrow $START" +%s)
log "sleeping until $(date -d @$at)"; sleep $((at - now))

restore() { ./engine.sh stop; kubectl -n ai scale deploy/ollama --replicas=1 | tee -a logs/overnight.log; }
trap restore EXIT
kubectl -n ai scale deploy/ollama --replicas=0 | tee -a logs/overnight.log; sleep 20

run() { # label engine model-key  (engine env vars come from the caller)
  log "start $1"
  if ./engine.sh start "$2" "$3" > "logs/record-$1-start.log" 2>&1; then
    tail -2 "logs/record-$1-start.log" | tee -a logs/overnight.log
    ./sweep.sh "$1" http://localhost:18000 m "$X" >> logs/overnight.log 2>&1
  else
    log "FAILED to start $1 (see logs/record-$1-start.log)"
  fi
  ./engine.sh stop; cp logs/last-engine.log "logs/record-$1-engine.log" 2>/dev/null; sleep 10
}

run vllm-2b-bf16            vllm     2b-bf16
run sglang-2b-bf16-default  sglang   2b-bf16
SGLANG_ARGS="--mamba-ssm-dtype bfloat16 --max-running-requests 32" \
run sglang-2b-bf16-tuned    sglang   2b-bf16
SLOTS=32 \
run llamacpp-2b-bf16        llamacpp 2b-bf16
VLLM_MEM=0.95 VLLM_ARGS="--max-num-seqs 32 --language-model-only" \
run vllm-4b-bf16            vllm     4b-bf16
# Track B: expected not to leave room for request state; the start log is the result either way.
VLLM_MEM=0.95 VLLM_ARGS="--max-num-seqs 32 --language-model-only" CONC="1 2 4 8" \
run vllm-9b-awq             vllm     9b-awq
SLOTS=8 CONC="1 2 4 8" \
run llamacpp-9b-q4          llamacpp 9b-q4

trap - EXIT; restore; sleep 60
log "start ollama-9b-q4 (as deployed)"
CONC="1 2 4 8" ./sweep.sh ollama-9b-q4 $OLLAMA qwen3.5:9b '{"think":false,"reasoning_effort":"none"}' >> logs/overnight.log 2>&1
log "ALL DONE"; ./report.sh $OUT | tee -a logs/overnight.log
