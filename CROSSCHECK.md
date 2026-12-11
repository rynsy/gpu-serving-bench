# Cross-check one point with GuideLLM

The numbers in the report come from `bench.py`, a load generator written for this benchmark.
Before publishing, one point is measured again with [GuideLLM](https://github.com/vllm-project/guidellm),
an independent tool, to show that `bench.py` does not flatter or penalise an engine.

The point: **vLLM, Qwen3.5-2B, chat workload, 8 concurrent requests, 60 s measured.**

Status: **run on 2026-11-14** with `xcheck.sh`. Result: `bench.py` 778.0 and 778.1 output tokens/s, GuideLLM 777.9; time per token 9.86 ms in both; median time to first token 115.6 ms against 110.9 ms. The measured window was 60.0 s, so `max_duration,seconds=75` with `warmup=15` is right. For throughput read GuideLLM's server-side figure (console "Output Tokens Per Sec"), not `output_tokens_per_second.successful.mean` in the JSON, which is a per-request statistic (761.5 here). Evidence: `results-record/xcheck/`.

## Version and docs

GuideLLM 0.8.1 (released 2026-10-08) is the current release on PyPI. The command-line syntax changed
in 0.7.0: every option is now `--<option> kind=<type>,key=value` (or one JSON string when a value is
nested), and `guidellm benchmark` became `guidellm run`. Older blog posts and answers use the
pre-0.7 flags (`--target`, `--rate-type`, `--max-seconds`) and no longer work.

- Running a benchmark, option syntax: https://github.com/vllm-project/guidellm/blob/v0.8.1/docs/en/getting-started/benchmark.md
- Old flag to new option table: https://github.com/vllm-project/guidellm/blob/v0.8.1/docs/en/guides/v0.7.0_migration_guide.md
- Backend options (`extras.body`, `ignore_eos`): https://github.com/vllm-project/guidellm/blob/v0.8.1/docs/en/guides/backends.md
- Metric definitions and the measurement window: https://github.com/vllm-project/guidellm/blob/v0.8.1/docs/en/guides/metrics.md

## Where to run it

On the GPU host, next to the engine. The engine listens on `127.0.0.1:18000` only, and running the load
generator from another machine through an SSH tunnel would add network time to every time-to-first-token sample.
Run it in the same engine session as a fresh `bench.py` point, one after the other, so both tools see
the same warm engine. Ollama must be off the GPU, as for any other run.

## Commands

```bash
cd ~/scratch/gpu-benchmark && \
./engine.sh start vllm 2b-bf16 && \
uv run -q --with httpx bench.py --url http://127.0.0.1:18000 --model m \
  --workload chat --concurrency 8 --duration 60 --warmup 15 \
  --extra '{"chat_template_kwargs":{"enable_thinking":false},"ignore_eos":true}' \
  --offset 908000 --label xcheck --out results/xcheck-bench-chat-c8.json && \
HF_HOME=$HOME/scratch/gpu-benchmark/hf HF_HUB_OFFLINE=1 \
uvx --from 'guidellm[recommended]==0.8.1' guidellm run \
  --backend '{"kind":"openai_http","target":"http://127.0.0.1:18000/v1","model":"m","extras":{"body":{"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}}}' \
  --tokenizer kind=huggingface_auto,model=Qwen/Qwen3.5-2B \
  --data kind=synthetic_text,prompt_tokens=206,output_tokens=256 \
  --profile kind=concurrent,streams=8,warmup=15 \
  --constraint kind=max_duration,seconds=75 \
  --seed kind=static,value=42 \
  --output kind=json,path=results/xcheck-guidellm-chat-c8.json && \
./engine.sh stop
```

Why each GuideLLM option is what it is:

| Option | Reason |
|---|---|
| `target=http://127.0.0.1:18000/v1` | GuideLLM strips a trailing `/v1` and appends `v1/chat/completions` itself, so the URL works with or without it. Chat completions and streaming are the defaults. |
| `model=m` | `engine.sh` serves every model under the name `m`. |
| `extras.body` | Same request settings as `bench.py`: temperature 0, thinking off. GuideLLM adds `ignore_eos: true`, `max_tokens` and `stream_options` on its own when `output_tokens` is set, which matches the `ignore_eos` the run of record uses. |
| `--tokenizer ... Qwen/Qwen3.5-2B` | GuideLLM needs a tokenizer to build prompts of a given length and by default looks up the backend's model name, which is `m` here. `HF_HOME` points at the cache the engine already uses so nothing is downloaded. |
| `prompt_tokens=206,output_tokens=256` | `bench.py` measured a mean of 206 prompt tokens for chat and asks for 256 output tokens. |
| `kind=concurrent,streams=8` | Closed loop with 8 streams, the same load model as `bench.py --concurrency 8`. |
| `warmup=15` | A number of 1 or more is seconds. Requests still run during warm-up; metrics are limited to the window after it. |
| `max_duration,seconds=75` | **Check:** this assumes the duration limit includes the 15 s warm-up, leaving 60 s measured. Read the measured window from the console summary or the JSON; if it shows 75 s measured, change this to 60 and rerun. |

`HF_HOME` points at `~/scratch/gpu-benchmark/hf`, which has the standard cache layout (a `hub/`
directory, checked 2026-11-12) and is what the engine containers mount as
`/root/.cache/huggingface`. If the tokenizer still fails to load, pass the snapshot directory:
`--tokenizer kind=huggingface_auto,model=<path to .../snapshots/15852e8c1636...>`.

The first `uvx` call downloads GuideLLM and its dependencies (the workstream notes several GB). Do
that outside a measurement and outside the gaming window; it does not touch the GPU.

## Comparing the numbers

```bash
cd ~/scratch/gpu-benchmark && \
jq '.summary | {tok_s: .output_tokens_per_s, ttft_p50: .ttft_ms.p50, ttft_p99: .ttft_ms.p99, tpot_p50: .tpot_ms.p50, errors, prompt: .prompt_tokens_mean, completion: .completion_tokens_mean}' \
  results/xcheck-bench-chat-c8.json && \
jq '.benchmarks[0].metrics | {tok_s: .output_tokens_per_second.successful.mean, ttft_p50: .time_to_first_token_ms.successful.percentiles.p50, ttft_p99: .time_to_first_token_ms.successful.percentiles.p99, itl_p50: .inter_token_latency_ms.successful.percentiles.p50}' \
  results/xcheck-guidellm-chat-c8.json
```

The GuideLLM paths follow its documented Python object model
(`benchmark.metrics.time_to_first_token_ms.successful.percentiles.p99`); if `jq` prints nulls, list
the keys with `jq '.benchmarks[0].metrics | keys'`. The console table at the end of the run shows
the same four numbers.

| bench.py | GuideLLM | Same thing? |
|---|---|---|
| `output_tokens_per_s` | `output_tokens_per_second` mean | Yes. Both count output tokens that arrive inside the measured window, whichever request they belong to. |
| `ttft_ms` p50, p99 | `time_to_first_token_ms` p50, p99 | Nearly. `bench.py` takes requests that start inside the window; GuideLLM also takes a request that started in warm-up if its first token landed inside the window. At 8 streams that is at most 8 extra samples. |
| `tpot_ms` | `inter_token_latency_ms` | Yes: both leave out the first token. Do not compare with GuideLLM's `time_per_output_token_ms`, which includes it. GuideLLM weights the percentile by tokens, `bench.py` by request; with fixed 256-token outputs that makes no difference. |

Known differences that are not errors:

- **Prompts differ.** GuideLLM samples text from *Pride and Prejudice*; `bench.py` sends a system
  prompt plus seeded word lists. Output length is fixed at 256 in both, so throughput and time per
  token should agree. GuideLLM's 206 tokens are the user text only; the chat template adds a few
  tokens on the server, so its prompts are slightly longer than `bench.py`'s. Time to first token
  may be a few percent higher for that reason.
- **Token timing.** `bench.py` stamps each streamed chunk and scales by the server's token count;
  GuideLLM does its own accounting. If the server puts several tokens in one chunk the per-token
  numbers can differ slightly; throughput cannot.

What counts as agreement: the gap between the two tools should be no larger than the spread
between `bench.py`'s own three repetitions of this point in `results/record/`
(`vllm-2b-bf16-chat-c8-r1..3.json`). As a rule of thumb, output tokens/s within 5% and p50 time to
first token within 10%. A larger gap in throughput means one of the tools is wrong about what it
counts, and the report should not go out until that is explained. Put both rows, and the gap, in
the report's method section.
