#!/usr/bin/env bash
# engine.sh start <engine> <model-key> | stop
# Starts one engine as container "bench" on localhost:18000 serving the model as "m",
# waits until it answers, and prints the load time. One engine at a time: the card has 12 GB.
set -euo pipefail
ROOT=${ROOT:-$HOME/scratch/gpu-benchmark}
VLLM=vllm/vllm-openai:v0.32.0
SGLANG=lmsysorg/sglang:v0.5.23-runtime
# tag server-cuda as pulled 2026-11-12 (local image ID d9ec5be717ea); used for the pilot and the run of record
LLAMACPP=ghcr.io/ggml-org/llama.cpp@sha256:d154fba060de774527c436ffecf74a64444874bfae2ad57b4be8faa7c52fb40c
CTX=${CTX:-8192}

if [[ $1 == stop ]]; then docker logs bench > "$ROOT/logs/last-engine.log" 2>&1 || true; docker rm -f bench >/dev/null 2>&1 || true; exit 0; fi
engine=$2 key=$3
case $key in
  2b-bf16)  hf=Qwen/Qwen3.5-2B;               gguf=Qwen3.5-2B-BF16.gguf ;;
  4b-bf16)  hf=Qwen/Qwen3.5-4B;               gguf=Qwen3.5-4B-BF16.gguf ;;
  9b-awq)   hf=cyankiwi/Qwen3.5-9B-AWQ-4bit;  gguf= ;;
  9b-q4)    hf=;                              gguf=Qwen3.5-9B-Q4_K_M.gguf ;;
  *) echo "unknown model key $key"; exit 2 ;;
esac
docker rm -f bench >/dev/null 2>&1 || true
common=(-d --name bench --gpus all --ipc=host -p 127.0.0.1:18000:8000 -e HF_HUB_OFFLINE=1)
t0=$(date +%s.%N)
case $engine in
  vllm)
    docker run "${common[@]}" -v "$ROOT/hf:/root/.cache/huggingface" $VLLM \
      --model "$hf" --served-model-name m --port 8000 --max-model-len "$CTX" \
      --gpu-memory-utilization "${VLLM_MEM:-0.90}" ${VLLM_ARGS:-} ;;
  sglang)
    docker run "${common[@]}" -v "$ROOT/hf:/root/.cache/huggingface" $SGLANG \
      python3 -m sglang.launch_server --model-path "$hf" --served-model-name m \
      --host 0.0.0.0 --port 8000 --context-length "$CTX" ${SGLANG_ARGS:-} ;;
  llamacpp)
    # llama.cpp divides -c across slots, so total context = slots x per-request context
    slots=${SLOTS:-8}
    docker run "${common[@]}" -v "$ROOT/gguf:/models" $LLAMACPP \
      -m "/models/$gguf" --alias m --host 0.0.0.0 --port 8000 -ngl 999 --jinja \
      -np "$slots" -c $((slots * ${SLOT_CTX:-4096})) --reasoning-budget 0 ${LLAMACPP_ARGS:-} ;;
  *) echo "unknown engine $engine"; exit 2 ;;
esac
for _ in $(seq 1 600); do
  if curl -sf -m 2 localhost:18000/v1/models >/dev/null 2>&1; then
    printf 'READY %s %s load_s=%.1f\n' "$engine" "$key" "$(echo "$(date +%s.%N) - $t0" | bc)"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader; exit 0
  fi
  if ! docker ps -q -f name=^bench$ | grep -q .; then echo "engine exited:"; docker logs --tail 40 bench 2>&1; exit 1; fi
  sleep 1
done
echo "timeout waiting for engine"; docker logs --tail 40 bench 2>&1; exit 1
