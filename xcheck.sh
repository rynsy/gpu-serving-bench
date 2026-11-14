#!/usr/bin/env bash
# xcheck.sh: one point (vLLM, Qwen3.5-2B, chat, 8 concurrent) measured by bench.py and then by
# GuideLLM 0.8.1 in the same engine session. See CROSSCHECK.md. Takes Ollama off the GPU and
# puts it back on any exit.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p results/xcheck logs
log() { echo "$(date +%F\ %T) $*" | tee -a logs/xcheck.log; }
restore() { ./engine.sh stop; kubectl -n ai scale deploy/ollama --replicas=1 | tee -a logs/xcheck.log; }
trap restore EXIT
kubectl -n ai scale deploy/ollama --replicas=0 | tee -a logs/xcheck.log; sleep 20
log "start vllm 2b-bf16"
./engine.sh start vllm 2b-bf16 > logs/xcheck-start.log 2>&1 || { log "engine failed to start"; exit 1; }
X='{"chat_template_kwargs":{"enable_thinking":false},"ignore_eos":true}'
for r in 1 2; do
  UV_OFFLINE=1 uv run -q --with httpx bench.py --url http://127.0.0.1:18000 --model m \
    --workload chat --concurrency 8 --duration 60 --warmup 15 --extra "$X" \
    --offset $((908000 + r * 100000)) --label xcheck --out "results/xcheck/bench-chat-c8-r$r.json" >> logs/xcheck.log 2>&1
done
log "guidellm"
HF_HOME=$HOME/scratch/gpu-benchmark/hf HF_HUB_OFFLINE=1 \
timeout 900 uvx --from 'guidellm[recommended]==0.8.1' guidellm run \
  --backend '{"kind":"openai_http","target":"http://127.0.0.1:18000/v1","model":"m","extras":{"body":{"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}}}' \
  --tokenizer kind=huggingface_auto,model=Qwen/Qwen3.5-2B \
  --data kind=synthetic_text,prompt_tokens=206,output_tokens=256 \
  --profile kind=concurrent,streams=8,warmup=15 \
  --constraint kind=max_duration,seconds=75 \
  --seed kind=static,value=42 \
  --output kind=json,path=results/xcheck/guidellm-chat-c8.json > logs/xcheck-guidellm.log 2>&1
log "guidellm exit=$?"
log "ALL DONE xcheck"
