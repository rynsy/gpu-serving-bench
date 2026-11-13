# GPU serving benchmark: field report (draft skeleton)

> Skeleton only, written 2026-11-12 before the run of record.
> `«PILOT»` marks a number or finding from the pilot pass (one 60 s run per point, indicative only).
> Every `«PILOT»` is **to be replaced by the run of record** (`results/record/`, three repetitions) or deleted.
> `«RESULT»` marks a gap that only the run of record can fill. `«TODO»` is a fact still to look up.
> Register: how I did it, not how to. Receipts and surprises.

**Candidate titles** (pick after the run of record; the title needs one true number):

- *I benchmarked vLLM, SGLang and llama.cpp on a 12 GB card. The model I planned to test did not fit.*
- *Same weights, same GPU, three serving engines: where they split is `«RESULT: concurrency at which the curves separate»` concurrent requests*
- *My Ollama box answers one request at a time. Here is what the same card does with a batching engine.*

---

## 1. The hook

`«RESULT: one surprising true thing with a number, first sentence.»`

Candidates from the pilot, to be confirmed or dropped:

- `«PILOT»` Up to 8 concurrent requests vLLM and SGLang are within about 3% of each other (chat: 778 vs 797 output tokens/s at 8). The difference between them only shows above that.
- `«PILOT»` At 32 concurrent requests vLLM reached 2,309 output tokens/s; SGLang at its defaults plateaued near 1,100 because it capped itself at 13 running requests on this card.
- `«PILOT»` The Ollama deployment I use every day gives 72 output tokens/s whatever the load, and a request arriving behind 7 others waits 25 s for its first token.

## 2. Setup

One machine, one consumer GPU, engines run one at a time.

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070, 12 GB (driver 580.159.03) |
| Host | Intel Core i7-14700, 62 GB RAM, Linux 7.0, Docker 29.9.3 |
| vLLM | `vllm/vllm-openai:v0.32.0` |
| SGLang | `lmsysorg/sglang:v0.5.23-runtime` |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp@sha256:d154fba060de774527c436ffecf74a64444874bfae2ad57b4be8faa7c52fb40c` (tag `server-cuda`, pulled 2026-11-12) |
| Ollama | `«TODO: version of the deployed Ollama»`, as deployed: `OLLAMA_NUM_PARALLEL=1` |
| Model, same-weights comparison | `Qwen/Qwen3.5-2B`, full precision (BF16), revision `15852e8c1636`; for llama.cpp the same weights as a BF16 GGUF `«TODO: GGUF source and file hash»` |
| Model, single-engine data point | `Qwen/Qwen3.5-4B`, full precision, revision `851bf6e806`, vLLM only |
| Model, what I actually run | Qwen3.5-9B at 4-bit: `cyankiwi/Qwen3.5-9B-AWQ-4bit` for vLLM, Q4_K_M GGUF for llama.cpp and Ollama `«TODO: revisions and file hashes»` |
| Harness | this repository: `bench.py` (load generator), `sweep.sh`, `engine.sh`, `overnight.sh`, `report.sh`, `plot.py` |

Each engine runs as a plain Docker container on `127.0.0.1:18000`, outside the Kubernetes cluster
that normally owns the GPU. The exact flags for every configuration are in `engine.sh` and
`overnight.sh`.

`«TODO: one sentence on why this card. It is the one I have, and 12 GB is where most people running models at home are.»`

## 3. Method

The load is closed-loop: N workers each send one streaming chat request after another, with N at
1, 2, 4, 8, 16 and 32. There are two workloads. *Chat* is about 200 prompt tokens in and 256 out.
*Triage* is about 3,000 prompt tokens in (a system prompt and a synthetic log excerpt; 3,084
measured) and 200 out, modelled on the log-triage job this machine runs on a schedule `«TODO: confirm against the real job's prompt size»`.
Every prompt is unique and seeded, so request *i* is the same text for every engine and no engine
can answer from a prefix cache built by an earlier request. Thinking is off and temperature is 0.
vLLM, SGLang and llama.cpp are told to ignore end-of-sequence, so every request produces the full output length; Ollama is not.

Each point is measured for 60 s after a 15 s warm-up and repeated three times; the tables give the
median and the figures show the range across the three. Only requests that start inside the
measured window count toward latency, and throughput counts every output token that arrives inside
it. Reported per point: output tokens per second, time to first token and time per output token at
p50 and p99, and the error count. GPU utilisation, memory and power are sampled once a second for
the whole sweep, and model load time is recorded when each engine starts.

Why these numbers and not one average: a single-stream tokens/s figure says how fast the model is,
not how the server behaves when requests overlap. Time to first token is where queueing shows up,
and p99 is where it shows up first. `«RESULT: point to the clearest example in the tables.»`

The load generator is a 139-line script in this repository rather than an established tool. To
check that it is not the source of any result, one point (vLLM, 2B, chat, 8 concurrent) is measured
again with GuideLLM 0.8.1; see `CROSSCHECK.md`. `«RESULT: both rows and the gap between them.»`

### Where the comparison is not fair

- **The same-weights comparison is on a 2B model, not the 4B I planned.** See section 5. A 2B
  model leaves most of the card free for request state, which favours engines that use that room.
- **vLLM vs SGLang is the clean comparison**: identical weights, identical revision, default
  settings. SGLang is also shown with one tuning flag (`--mamba-ssm-dtype bfloat16`) because its
  default leaves capacity unused on this card; it is labelled as tuned.
- **llama.cpp is a labelled reference, not a third contestant.** Same weights, different file
  format (BF16 GGUF) and a different runtime design. It was given 32 slots.
- **The 9B runs do not use identical weights.** AWQ 4-bit and Q4_K_M are different quantisations
  of the same model. They answer "what would I run", not "which engine is faster".
- **Ollama is measured as deployed**, with `OLLAMA_NUM_PARALLEL=1`. That is a setting, not a limit
  of the engine; the number describes my deployment.
- **Three repetitions of 60 s** is short. It was cut from 90 s so the overnight run finished before
  the machine was needed again. `«RESULT: repetition spread, and whether any point is too noisy to rank.»`
- The machine was on Wi-Fi and its router was scheduled to reboot at 04:00, during the run. The load generator and
  engine are on the same host, so this should not matter. `«RESULT: confirm no dip in the points measured around 04:00.»`
- TensorRT-LLM is not in this version (last release April 2026, and it needs a build step per model).

## 4. Results

`«RESULT: figures from the run of record.»` Generate with:

```bash
uv run plot.py results/record --only 2b --tag 2b && \
uv run plot.py results/record --only 9b --tag 9b && \
uv run plot.py results/record
```

- Figure 1: `figures/throughput-2b.png`. Output tokens/s vs concurrency, same weights, chat and triage.
- Figure 2: `figures/ttft-2b.png`. Time to first token p50 and p99 vs concurrency, same weights.
- Figure 3: `figures/throughput-9b.png` and `figures/ttft-9b.png`. The 9B model as I would run it.

### Table 1. Same weights (Qwen3.5-2B, BF16), all engines

`«RESULT»` Paste from `report.sh`. This turns its output into a Markdown table:

```bash
./report.sh results/record | awk -F'  +' 'BEGIN{OFS=" | "} {$1=$1; print "| " $0 " |"} NR==1{s="|"; for(i=1;i<=NF;i++) s=s"---|"; print s}'
```

Median of three repetitions; `errors` is the total across them. `report.sh` prints the run with
the median throughput, so its latency columns are that run's.

| engine | workload | conc | tok/s | ttft_p50_ms | ttft_p99_ms | tpot_p50_ms | tpot_p99_ms | errors | reps |
|---|---|---|---|---|---|---|---|---|---|
| vllm-2b-bf16 | chat | 1 | `«RESULT»` | | | | | | 3 |
| vllm-2b-bf16 | chat | … | | | | | | | |
| sglang-2b-bf16-default | chat | 1 | `«RESULT»` | | | | | | 3 |
| sglang-2b-bf16-tuned | chat | 1 | `«RESULT»` | | | | | | 3 |
| llamacpp-2b-bf16 | chat | 1 | `«RESULT»` | | | | | | 3 |
| … | triage | … | | | | | | | |

### Table 2. The 9B model at 4-bit (not identical weights)

Rows: `vllm-9b-awq`, `llamacpp-9b-q4`, `ollama-9b-q4`; concurrency 1 to 8. `«RESULT»`

### Table 3. vLLM on the 4B model (single engine)

Rows: `vllm-4b-bf16`. `«RESULT»`

### Table 4. Start-up time and memory

| engine | model | load time, s | GPU memory after load, MiB |
|---|---|---|---|
| `«RESULT: from logs/record-<label>-start.log, the READY line and the line after it»` | | | |

`«PILOT»` vLLM took about 100 s to start (CUDA graph profiling), SGLang about 50 s, llama.cpp a few seconds.

`«RESULT: GPU utilisation and power at saturation, from results/record/<label>-gpu.csv. plot.py does not draw these yet.»`

## 5. The surprises

Each of these is from the pilot. Keep the ones the run of record confirms, with its numbers.

### The 4B model did not fit usefully in 12 GB

`«PILOT»` At full precision the 4B model takes 8.6 GB of the 12 GB. vLLM would not start until the
vision encoder was dropped (`--language-model-only`), the memory cap raised to 0.95 and
`--max-num-seqs 32` set, which left 1.6 GB for request state. SGLang 0.5.23 rejects
`--language-model-only` for this model; with the weights loaded it capped itself at 3 running
requests and then ran out of memory during start-up. So the same-weights comparison moved to the
2B model, and vLLM on the 4B stays as a single-engine data point.

### A hybrid model costs memory per concurrent request

`«PILOT»` Qwen3.5 is a hybrid model: each request carries linear-attention state as well as the
usual cache. Both engines size that state per concurrent request, and that sizing is what breaks
on a small card. `«TODO: one paragraph, with the log lines from each engine that show the sizing.»`

### vLLM and SGLang are the same until the queue starts

`«PILOT»` Within about 3% up to 8 concurrent requests (chat: 778 vs 797 output tokens/s at 8).
Above that, SGLang's default caps running requests at 13 on this card and plateaus near 1,100
output tokens/s with seconds of queueing, while vLLM reaches 2,309 at 32 with 265 ms to first
token. With `--mamba-ssm-dtype bfloat16` SGLang's cap rises to 26.
`«RESULT: sglang-2b-bf16-tuned vs vllm-2b-bf16. Does one flag close the gap?»`

### llama.cpp keeps up for one stream and falls behind under load

`«PILOT»` Same weights as BF16 GGUF, 32 slots: 108 output tokens/s for one stream (vLLM 116), 887
at 32 (vLLM 2,309). One request error at triage concurrency 2, not yet explained.
`«RESULT: does the error recur? If so, what is it?»`

### Ollama as I had it deployed serves one request at a time

`«PILOT»` 9B Q4_K_M with `OLLAMA_NUM_PARALLEL=1`: 72 output tokens/s regardless of load. Requests
queue, so time to first token is 3.6 s at 2 concurrent and 25 s at 8.
`«RESULT: llamacpp-9b-q4 and vllm-9b-awq on the same card. Did the AWQ model leave room for request state at all? overnight.sh expects it may not; the start log is the result either way.»`

### Start-up time is part of the cost

`«PILOT»` About 100 s for vLLM, 50 s for SGLang, a few seconds for llama.cpp. On a machine where
the GPU changes hands every evening, that is paid daily.

## 6. When to pick which

`«RESULT: the decision rule. Write it only from the run of record.»` The question this was run to
answer: what is the highest capability I can get on this machine, at what performance, and what
would it let me do? Most of my use is asynchronous or scheduled, so capability outranks response
time.

- One user, one request at a time: `«RESULT»`
- Scheduled jobs that overlap, or several agents at once: `«RESULT»`
- A card where the model barely fits: `«RESULT»`
- What I am changing on my own machine as a result: `«RESULT»`

Not measured here, planned as a follow-up: the 27B model I also run, which is 17 GB and so splits
across GPU and CPU.

## 7. Reproduce it

`«TODO: write when the repository goes public.»` Outline:

1. What you need: an NVIDIA GPU with Docker and the NVIDIA container runtime, `uv`, `jq`.
2. Download the models (`«TODO: commands, with revisions»`).
3. `./engine.sh start vllm 2b-bf16`, then `./sweep.sh <label> http://localhost:18000 m '<extra json>'`.
4. `./report.sh results` and `uv run plot.py results`.
5. The full overnight protocol is `overnight.sh`.
6. Raw results for every table in this report are in `«TODO: where the run-of-record results are published»`.

## Checklist before publishing

- [ ] Every `«PILOT»` replaced by a run-of-record number, or removed.
- [ ] Every `«RESULT»` and `«TODO»` filled.
- [ ] GuideLLM cross-check done and its row in section 3.
- [ ] Repetition spread stated; any point too noisy to rank is called out.
- [ ] Figures regenerated from `results/record`.
- [ ] Repository made public.
