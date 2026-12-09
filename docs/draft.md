# Three serving engines on a 12 GB card, and the model I actually run

> Draft, 2026-11-14, from the run of record (`results-record/`). `«TODO»` marks a fact still to
> confirm before publishing. `| tool | output tokens/s | first token p50, ms | first token p99, ms | per token p50, ms | errors |
|---|---|---|---|---|---|
| `bench.py`, run 1 | 778.0 | 115.6 | 137.1 | 9.86 | 0 |
| `bench.py`, run 2 | 778.1 | 115.7 | 128.9 | 9.86 | 0 |
| GuideLLM 0.8.1 | 777.9 | 110.9 | 146.4 | 9.86 | 0 |

The two tools agree on throughput to within 0.03% and on time per token exactly. GuideLLM's median
time to first token is 4% lower. Its measured window was 60.0 s, the same as `bench.py`'s. The
GuideLLM throughput is its server-side figure (output tokens per second across all requests); its
prompts averaged 218 tokens against 206.

This check also showed something the three repetitions could not. The same point in the run of
record, measured two nights earlier, was 749 tokens/s, 4% lower than this session's 778. Repetitions
inside one engine session agree to 0.2%, but a restart of the engine on another day moved the
number by 4%. Differences between engines smaller than about 5% should not be read as a ranking.` is filled from the GuideLLM cross-check.
> Register: how I did it, not how to. Receipts and surprises.

**Candidate titles:**

- *My Ollama box answers one request at a time. The same card does six times the work with a batching engine.*
- *I benchmarked vLLM, SGLang and llama.cpp on a 12 GB card. The model I planned to test did not fit.*
- *Same weights, same GPU, three serving engines: identical up to 8 concurrent requests, then they split*

---

## 1. The short version

The Ollama deployment I use every day produces 73 output tokens a second whether one request is
waiting or eight. With eight in the queue, the last one waits 25 seconds for its first token. On
the same RTX 4070, with the same 9B model at 4-bit, vLLM produces 453 tokens a second across eight
requests and the first token arrives in half a second.

Three other things I did not expect:

- vLLM and SGLang, on identical weights, are within 3% of each other up to 8 concurrent requests,
  which is inside the 4% I saw the same engine move between two days. They only separate above that, and at defaults SGLang stops scaling at 12 running requests on
  this card.
- The 4B model I planned to compare them on takes 8.6 GB of the 12 GB at full precision and left
  too little room for either engine to serve it well. The comparison moved to the 2B model.
- The largest model I run, a 27B that spills onto the CPU, manages 6.4 tokens a second with the
  GPU sitting at 19% utilisation.

## 2. Setup

One machine, one consumer GPU, engines run one at a time.

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070, 12 GB (12,282 MiB, driver 580.159.03; `nvidia-smi`, 2026-11-23) |
| Host | Intel Core i7-14700 (20 cores, 28 threads), 62 GB RAM, Linux 7.0, Docker 29.9.3 |
| vLLM | `vllm/vllm-openai:v0.32.0` |
| SGLang | `lmsysorg/sglang:v0.5.23-runtime` |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp@sha256:d154fba060de774527c436ffecf74a64444874bfae2ad57b4be8faa7c52fb40c` (tag `server-cuda`, pulled 2026-11-12) |
| Ollama | `ollama/ollama:0.40.11`, as deployed: `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, flash attention on, 32,768-token context |
| Model, same-weights comparison | `Qwen/Qwen3.5-2B`, full precision (BF16), revision `15852e8c1636`; for llama.cpp the same weights as `Qwen3.5-2B-BF16.gguf` from `unsloth/Qwen3.5-2B-GGUF` (commit `f6d5376b`, sha256 `dc11be2c…9f1`) |
| Model, single-engine data point | `Qwen/Qwen3.5-4B`, full precision, revision `851bf6e806`, vLLM only |
| Model, what I run daily | Qwen3.5-9B at 4-bit: `cyankiwi/Qwen3.5-9B-AWQ-4bit` for vLLM; `Qwen3.5-9B-Q4_K_M.gguf` from `unsloth/Qwen3.5-9B-GGUF` (sha256 `03b74727…7e8`) for llama.cpp; Ollama's own `qwen3.5:9b` |
| Model, the largest I run | Ollama `qwen3.5:27b` (27.8B parameters, Q4_K_M, 17 GB) |
| Harness | this repository: `bench.py` (load generator), `sweep.sh`, `engine.sh`, `overnight.sh`, `run27.sh`, `xcheck.sh`, `report.sh`, `plot.py` |

Each engine runs as a plain Docker container on `127.0.0.1:18000`, outside the Kubernetes cluster
that normally owns the GPU. The exact flags for every configuration are in `engine.sh` and
`overnight.sh`. This is the card I have, and 12 GB is a common size for people running models at
home.

## 3. Method

The load is closed-loop: N workers each send one streaming chat request after another, with N at
1, 2, 4, 8, 16 and 32 (1 to 8 for the 9B model). There are two workloads. *Chat* is 206 prompt
tokens in and 256 out. *Triage* is about 3,084 prompt tokens in (a system prompt and a synthetic
log excerpt) and 200 out, modelled on a log-triage job this machine runs on a schedule. Every
prompt is unique and seeded, so request *i* is the same text for every engine and no engine can
answer from a prefix cache built by an earlier request. Thinking is off and temperature is 0.
vLLM, SGLang and llama.cpp are told to ignore end-of-sequence, so every request produces the full
output length; Ollama is not, and produced the full length anyway.

Each point is measured for 60 s after a 15 s warm-up and repeated three times; the tables give the
run with the median throughput and the figures show the range across the three. Only requests that
start inside the measured window count toward latency, and throughput counts every output token
that arrives inside it. GPU utilisation, memory and power are sampled once a second.

A single-stream tokens-per-second figure says how fast the model is, not how the server behaves
when requests overlap. Time to first token is where queueing shows up. The clearest example is
SGLang at defaults on the chat workload: throughput looks flat from 16 to 32 concurrent requests
(966 to 989 tokens/s), while median time to first token goes from 174 ms to 6.3 s.

**Repeatability.** Across the 84 points the median spread between the three repetitions is 0.2% of
throughput. Seven points exceed 2%; the worst that matters is llama.cpp triage at 16 concurrent
(316, 351, 350 tokens/s). One Ollama point is a cold start, not noise: the first chat repetition
at concurrency 1 measured 43 tokens/s because the model was still loading inside the window; the
other two measured 72.9.

**Cross-check.** The load generator is a short script in this repository, not an established
tool. One point (vLLM, 2B, chat, 8 concurrent) was measured again with GuideLLM 0.8.1 in the same
engine session; method in `CROSSCHECK.md`.

| tool | output tokens/s | first token p50, ms | first token p99, ms | per token p50, ms | errors |
|---|---|---|---|---|---|
| `bench.py`, run 1 | 778.0 | 115.6 | 137.1 | 9.86 | 0 |
| `bench.py`, run 2 | 778.1 | 115.7 | 128.9 | 9.86 | 0 |
| GuideLLM 0.8.1 | 777.9 | 110.9 | 146.4 | 9.86 | 0 |

The two tools agree on throughput to within 0.03% and on time per token exactly. GuideLLM's median
time to first token is 4% lower. Its measured window was 60.0 s, the same as `bench.py`'s. The
GuideLLM throughput is its server-side figure (output tokens per second across all requests); its
prompts averaged 218 tokens against 206.

This check also showed something the three repetitions could not. The same point in the run of
record, measured two nights earlier, was 749 tokens/s, 4% lower than this session's 778. Repetitions
inside one engine session agree to 0.2%, but a restart of the engine on another day moved the
number by 4%. Differences between engines smaller than about 5% should not be read as a ranking.

### Where the comparison is not fair

- **The same-weights comparison is on a 2B model, not the 4B I planned** (section 5). A 2B model
  leaves most of the card free for request state, which favours engines that use that room.
- **vLLM vs SGLang is the clean comparison**: identical weights, identical revision, default
  settings. SGLang is also shown with two flags (`--mamba-ssm-dtype bfloat16 --max-running-requests 32`)
  because its default leaves capacity unused on this card; that row is labelled tuned.
- **llama.cpp is a labelled reference, not a third contestant.** Same weights, different file
  format and runtime design. It was given 32 slots (8 for the 9B model).
- **The 9B runs do not use identical weights.** AWQ 4-bit and Q4_K_M are different quantisations
  of the same model. They answer "what would I run", not "which engine is faster".
- **Ollama is measured as deployed**, with one request at a time. That is a setting, not a limit
  of the engine; the number describes my deployment.
- **The run was split across a reboot.** The machine installs updates and reboots itself at 04:00.
  The first two configurations ran 02:05 to 03:41 on 2026-11-13; the rest ran 09:45 to 13:50 the
  same day after I found the run dead. For about nine minutes during the vLLM 4B chat points a CI
  job was building container images on the same host. Those points agree with their other
  repetitions to within 0.1%, so they stand.
- **llama.cpp dropped four requests** out of the whole run (2B: chat at 1, triage at 2 and at 32;
  9B: triage at 1), each a closed connection with no response. The server logs show no error,
  crash or truncation at those times. That pattern fits the client reusing a keep-alive
  connection the server had already closed, which would make it an artefact of the load
  generator against this server; I have not reproduced it to prove that. Four requests do not
  move any number in the tables.
- TensorRT-LLM is not in this version (last release April 2026, and it needs a build step per model).

## 4. Results

Figures are in `results-record/figures/`:

- `throughput-2b.png`, `ttft-2b.png`: same weights, all engines.
- `throughput-9b.png`, `ttft-9b.png`: the 9B model as I would run it.
- `throughput.png`, `ttft.png`: everything.

### Table 1. Same weights (Qwen3.5-2B, BF16)

| engine | workload | concurrent | tokens/s | first token p50, ms | first token p99, ms | per token p50, ms | errors |
|---|---|---|---|---|---|---|---|
| llamacpp-2b-bf16 | chat | 1 | 108 | 54 | 56 | 9.1 | 1 |
| llamacpp-2b-bf16 | chat | 2 | 195 | 92 | 111 | 9.9 | 0 |
| llamacpp-2b-bf16 | chat | 4 | 338 | 132 | 138 | 11.3 | 0 |
| llamacpp-2b-bf16 | chat | 8 | 534 | 247 | 254 | 14.0 | 0 |
| llamacpp-2b-bf16 | chat | 16 | 746 | 483 | 546 | 19.6 | 0 |
| llamacpp-2b-bf16 | chat | 32 | 890 | 436 | 605 | 34.0 | 0 |
| llamacpp-2b-bf16 | triage | 1 | 96 | 259 | 264 | 9.2 | 0 |
| llamacpp-2b-bf16 | triage | 2 | 158 | 518 | 534 | 10.1 | 1 |
| llamacpp-2b-bf16 | triage | 4 | 238 | 810 | 938 | 13.0 | 0 |
| llamacpp-2b-bf16 | triage | 8 | 294 | 918 | 1,009 | 21.1 | 0 |
| llamacpp-2b-bf16 | triage | 16 | 350 | 892 | 1,546 | 39.1 | 0 |
| llamacpp-2b-bf16 | triage | 32 | 400 | 959 | 1,345 | 72.8 | 1 |
| sglang-2b-bf16-default | chat | 1 | 113 | 25 | 26 | 8.7 | 0 |
| sglang-2b-bf16-default | chat | 2 | 214 | 39 | 47 | 9.2 | 0 |
| sglang-2b-bf16-default | chat | 4 | 411 | 66 | 69 | 9.5 | 0 |
| sglang-2b-bf16-default | chat | 8 | 767 | 117 | 124 | 10.0 | 0 |
| sglang-2b-bf16-default | chat | 16 | 966 | 174 | 3,489 | 11.9 | 0 |
| sglang-2b-bf16-default | chat | 32 | 989 | 6,278 | 6,490 | 11.5 | 0 |
| sglang-2b-bf16-default | triage | 1 | 102 | 185 | 193 | 8.9 | 0 |
| sglang-2b-bf16-default | triage | 2 | 179 | 268 | 361 | 9.6 | 0 |
| sglang-2b-bf16-default | triage | 4 | 300 | 632 | 707 | 11.3 | 0 |
| sglang-2b-bf16-default | triage | 8 | 456 | 878 | 1,392 | 13.7 | 0 |
| sglang-2b-bf16-default | triage | 16 | 522 | 1,974 | 5,368 | 16.6 | 0 |
| sglang-2b-bf16-default | triage | 32 | 520 | 9,612 | 10,626 | 16.5 | 0 |
| sglang-2b-bf16-tuned | chat | 1 | 119 | 24 | 28 | 8.3 | 0 |
| sglang-2b-bf16-tuned | chat | 2 | 225 | 37 | 44 | 8.8 | 0 |
| sglang-2b-bf16-tuned | chat | 4 | 437 | 63 | 66 | 8.9 | 0 |
| sglang-2b-bf16-tuned | chat | 8 | 826 | 113 | 117 | 9.3 | 0 |
| sglang-2b-bf16-tuned | chat | 16 | 1,335 | 154 | 228 | 11.3 | 0 |
| sglang-2b-bf16-tuned | chat | 32 | 2,009 | 325 | 3,489 | 12.1 | 0 |
| sglang-2b-bf16-tuned | triage | 1 | 107 | 179 | 182 | 8.5 | 0 |
| sglang-2b-bf16-tuned | triage | 2 | 187 | 345 | 348 | 9.4 | 0 |
| sglang-2b-bf16-tuned | triage | 4 | 317 | 610 | 677 | 10.8 | 0 |
| sglang-2b-bf16-tuned | triage | 8 | 491 | 847 | 1,335 | 12.8 | 0 |
| sglang-2b-bf16-tuned | triage | 16 | 636 | 1,557 | 2,652 | 17.9 | 0 |
| sglang-2b-bf16-tuned | triage | 32 | 715 | 3,324 | 8,067 | 23.1 | 0 |
| vllm-2b-bf16 | chat | 1 | 110 | 37 | 57 | 8.9 | 0 |
| vllm-2b-bf16 | chat | 2 | 207 | 48 | 64 | 9.5 | 0 |
| vllm-2b-bf16 | chat | 4 | 400 | 65 | 88 | 9.8 | 0 |
| vllm-2b-bf16 | chat | 8 | 749 | 118 | 135 | 10.2 | 0 |
| vllm-2b-bf16 | chat | 16 | 1,346 | 161 | 222 | 11.3 | 0 |
| vllm-2b-bf16 | chat | 32 | 2,198 | 264 | 403 | 13.5 | 0 |
| vllm-2b-bf16 | triage | 1 | 99 | 214 | 240 | 9.1 | 0 |
| vllm-2b-bf16 | triage | 2 | 172 | 378 | 406 | 9.9 | 0 |
| vllm-2b-bf16 | triage | 4 | 290 | 563 | 691 | 11.0 | 0 |
| vllm-2b-bf16 | triage | 8 | 440 | 673 | 824 | 14.8 | 0 |
| vllm-2b-bf16 | triage | 16 | 609 | 603 | 844 | 23.6 | 0 |
| vllm-2b-bf16 | triage | 32 | 734 | 760 | 785 | 41.6 | 0 |

### Table 2. The 9B model at 4-bit (not identical weights)

| engine | workload | concurrent | tokens/s | first token p50, ms | first token p99, ms | per token p50, ms | errors |
|---|---|---|---|---|---|---|---|
| llamacpp-9b-q4 | chat | 1 | 76 | 121 | 123 | 12.6 | 0 |
| llamacpp-9b-q4 | chat | 2 | 136 | 229 | 236 | 13.9 | 0 |
| llamacpp-9b-q4 | chat | 4 | 222 | 431 | 450 | 16.3 | 0 |
| llamacpp-9b-q4 | chat | 8 | 304 | 813 | 830 | 23.5 | 0 |
| llamacpp-9b-q4 | triage | 1 | 60 | 752 | 785 | 12.9 | 1 |
| llamacpp-9b-q4 | triage | 2 | 80 | 1,506 | 1,537 | 14.4 | 0 |
| llamacpp-9b-q4 | triage | 4 | 102 | 2,326 | 2,736 | 30.3 | 0 |
| llamacpp-9b-q4 | triage | 8 | 143 | 2,606 | 2,843 | 42.4 | 0 |
| ollama-9b-q4 | chat | 1 | 73 | 113 | 138 | 13.4 | 0 |
| ollama-9b-q4 | chat | 2 | 73 | 3,639 | 3,679 | 13.4 | 0 |
| ollama-9b-q4 | chat | 4 | 73 | 10,652 | 10,700 | 13.3 | 0 |
| ollama-9b-q4 | chat | 8 | 73 | 24,760 | 24,876 | 13.4 | 0 |
| ollama-9b-q4 | triage | 1 | 57 | 836 | 846 | 13.6 | 0 |
| ollama-9b-q4 | triage | 2 | 57 | 4,372 | 4,393 | 13.6 | 0 |
| ollama-9b-q4 | triage | 4 | 57 | 11,454 | 11,502 | 13.6 | 0 |
| ollama-9b-q4 | triage | 8 | 57 | 25,620 | 25,665 | 13.6 | 0 |
| vllm-9b-awq | chat | 1 | 70 | 84 | 88 | 14.1 | 0 |
| vllm-9b-awq | chat | 2 | 131 | 132 | 141 | 15.0 | 0 |
| vllm-9b-awq | chat | 4 | 246 | 237 | 248 | 15.3 | 0 |
| vllm-9b-awq | chat | 8 | 453 | 451 | 459 | 16.0 | 0 |
| vllm-9b-awq | triage | 1 | 54 | 844 | 849 | 14.3 | 0 |
| vllm-9b-awq | triage | 2 | 87 | 1,404 | 1,659 | 15.2 | 0 |
| vllm-9b-awq | triage | 4 | 123 | 2,368 | 2,860 | 20.7 | 0 |
| vllm-9b-awq | triage | 8 | 124 | 2,502 | 3,276 | 51.2 | 0 |

### Table 3. vLLM on the 4B model (single engine)

| engine | workload | concurrent | tokens/s | first token p50, ms | first token p99, ms | per token p50, ms | errors |
|---|---|---|---|---|---|---|---|
| vllm-4b-bf16 | chat | 1 | 53 | 63 | 72 | 18.6 | 0 |
| vllm-4b-bf16 | chat | 2 | 100 | 84 | 96 | 19.7 | 0 |
| vllm-4b-bf16 | chat | 4 | 193 | 142 | 150 | 20.2 | 0 |
| vllm-4b-bf16 | chat | 8 | 358 | 262 | 274 | 21.3 | 0 |
| vllm-4b-bf16 | chat | 16 | 647 | 338 | 507 | 23.6 | 0 |
| vllm-4b-bf16 | chat | 32 | 820 | 724 | 7,470 | 27.4 | 0 |
| vllm-4b-bf16 | triage | 1 | 47 | 504 | 517 | 19.0 | 0 |
| vllm-4b-bf16 | triage | 2 | 80 | 927 | 959 | 20.7 | 0 |
| vllm-4b-bf16 | triage | 4 | 133 | 1,301 | 1,599 | 23.5 | 0 |
| vllm-4b-bf16 | triage | 8 | 194 | 1,393 | 1,696 | 33.3 | 0 |
| vllm-4b-bf16 | triage | 16 | 187 | 9,802 | 10,906 | 46.6 | 0 |
| vllm-4b-bf16 | triage | 32 | 185 | 24,054 | 29,895 | 46.5 | 0 |

### Table 4. The 27B model through Ollama, split across CPU and GPU

480 s measured per point. Concurrency 1 is three repetitions; concurrency 2 is one.

| workload | concurrent | tokens/s | first token p50 | whole request p50 | per token p50, ms |
|---|---|---|---|---|---|
| chat | 1 | 6.4 | 0.9 s | 40 s | 154 |
| chat | 2 | 5.5 | 42 s | 83 s | 164 |
| triage | 1 | 5.2 | 5.9 s | 38 s | 161 |
| triage | 2 | 3.3 | 70 s | 121 s | 256 |

Ollama reports the model as 46% on CPU and 54% on GPU. During the run the GPU held 11.0 GB but ran
at a median 19% utilisation and 49 W; the CPU ran at a median 34% across 28 threads, about nine and
a half cores.

### Table 5. Start-up time, memory and power

| configuration | load time, s | GPU memory after load, MiB | GPU power under load, W (median) |
|---|---|---|---|
| vLLM 2B | 111 | 9,840 | 169 |
| SGLang 2B, default | 54 | 8,743 | not extracted |
| SGLang 2B, tuned | 54 | 8,611 | 169 |
| llama.cpp 2B | 2.4 | 6,394 | 141 |
| vLLM 4B | 89 | 10,522 | not extracted |
| vLLM 9B AWQ | 90 | 9,778 | 178 |
| llama.cpp 9B Q4 | 3.5 | 6,947 | 194 |
| Ollama 9B Q4 | already loaded | 7,477 (peak) | 194 |

vLLM and SGLang reserve most of the card at start-up whatever the model size; llama.cpp takes what
the weights and its slots need.

## 5. The surprises

### The 4B model did not fit usefully in 12 GB

At full precision the 4B model takes 8.6 GB of the 12 GB. vLLM would not start until the vision
encoder was dropped (`--language-model-only`), the memory cap raised to 0.95 and
`--max-num-seqs 32` set. It then serves short prompts well (820 tokens/s at 32 concurrent) and
long ones badly: on triage, throughput stops rising at 8 concurrent requests (about 190 tokens/s)
and median time to first token reaches 10 s at 16 and 24 s at 32. SGLang 0.5.23 rejects
`--language-model-only` for this model; with the full weights loaded it capped itself at 3 running
requests and then ran out of memory during start-up. So the same-weights comparison moved to the
2B model, and vLLM on the 4B stays as a single-engine data point.

### A hybrid model costs memory per concurrent request

Qwen3.5 is a hybrid model: each request carries recurrent state as well as the usual attention
cache. Both engines size that state per concurrent request. SGLang says so at start-up on the 2B
model:

```
max_running_requests is capped to 12 by the mamba state cache (max_mamba_cache_size=63, 5 state slots per request)
Mamba Cache is allocated. max_mamba_cache_size: 63, conv_state size: 0.04GB, ssm_state size: 1.12GB
```

vLLM on the 9B model, after loading 7.5 GB of weights:

```
Available KV cache memory: 1.3 GiB
GPU KV cache size: 29,789 tokens, Maximum concurrency for 8,192 tokens per request: 3.64x
```

That second line explains the 9B triage result: with 3,084-token prompts, vLLM's throughput stops
rising at 4 concurrent requests (123 tokens/s at 4, 124 at 8).

### vLLM and SGLang are the same until the queue starts

Up to 8 concurrent requests they are within 3% (chat at 8: vLLM 749, SGLang default 767, SGLang
tuned 826 tokens/s). Above that, SGLang at defaults runs 12 requests at a time on this card and
levels off near 990 tokens/s with seconds of queueing, while vLLM reaches 2,198 at 32 with 264 ms
to first token. Storing the recurrent state at half precision and raising the request cap
(`--mamba-ssm-dtype bfloat16 --max-running-requests 32`) takes SGLang to 2,009 tokens/s at 32, 9%
behind vLLM, with a worse tail: p99 time to first token 3.5 s against vLLM's 0.4 s. On long
prompts the two finish together (triage at 32: vLLM 734, SGLang tuned 715), but SGLang's median
first token takes 3.3 s against vLLM's 0.8 s.

### llama.cpp keeps up for one stream and falls behind under load

Same weights as a BF16 GGUF, 32 slots: 108 tokens/s for one stream (vLLM 111), 535 at 8 (vLLM 749)
and 890 at 32 (vLLM 2,198). It starts in under three seconds and uses 6.4 GB where the others
reserve 9 to 10.

### Ollama as I had it deployed serves one request at a time

9B at Q4_K_M with `OLLAMA_NUM_PARALLEL=1`: 73 tokens/s at every concurrency. Requests queue, so
median time to first token is 3.6 s at 2 concurrent, 10.7 s at 4 and 24.8 s at 8. The same file
format under llama.cpp with 8 slots gives 304 tokens/s at 8 with 0.8 s to first token. vLLM with
the AWQ build gives 453. For one request at a time all three are within 10% of each other
(73, 77, 70).

On long prompts the order changes. vLLM runs out of cache room and llama.cpp passes it at 8
concurrent (143 against 124 tokens/s).

### A model that spills onto the CPU is ten times slower, and the GPU idles

The 27B model is 17 GB at 4-bit. Ollama puts 54% of it on the GPU and the rest on the CPU, and the
CPU half sets the pace: 6.4 tokens/s against the 9B model's 73, with the GPU at 19% utilisation.
A 256-token answer takes 40 seconds. A second request arriving at the same time waits 42 seconds
for its first token. With two requests in flight the measured rate also fell (5.5 tokens/s on
chat, 3.3 on triage, time per token up from 161 to 256 ms on triage); that is one repetition and I
have not explained it.

### Start-up time is part of the cost

About 110 s for vLLM on the 2B model, 54 s for SGLang, under 4 s for llama.cpp. On a machine where
the GPU changes hands every evening, that is paid daily.

## 6. When to pick which

The question this was run to answer: what is the highest capability I can get on this machine, at
what performance, and what would it let me do? Most of my use is asynchronous or scheduled, so
capability outranks response time.

- **One user, one request at a time:** it does not matter. Ollama, llama.cpp and vLLM are within
  10% on the 9B model. Keep whichever is easiest to run.
- **Scheduled jobs that overlap, or several agents at once:** a batching engine. On the 9B model
  that is six times the throughput at 8 concurrent short requests (vLLM), or four times with
  llama.cpp and no change of file format. For long prompts on this card llama.cpp is the safer
  choice above 4 concurrent requests.
- **A card where the model barely fits:** check how much memory is left for request state before
  trusting any concurrency number. The 4B at full precision and the 9B AWQ on long prompts both
  stopped scaling at 4 to 8 concurrent requests for that reason.
- **The largest model, for overnight work:** the 27B is usable at 6 tokens/s if nothing is
  waiting on it. A report of 2,000 output tokens takes a little over five minutes. It cannot
  share the machine: a second request queues behind the first for most of a minute, and it uses
  about a third of the CPU while it runs.
- **What I am changing on my own machine:** replacing Ollama with llama.cpp behind llama-swap, a small proxy that starts the right `llama-server` for each request and unloads the previous one, so one 12 GB card still serves several models one at a time. The 9B gets parallel slots, which is where llama.cpp's 304 tokens/s against Ollama's 73 came from. The 27B keeps partial GPU offload for single overnight jobs. I chose llama.cpp over vLLM for the 9B because it starts in seconds rather than about 100 s, and swapping models is the normal case on this card. I didn't measure raising `OLLAMA_NUM_PARALLEL`. Ollama reserves the full context per slot, and on a 12 GB card that pushes layers onto the CPU, so I took the engine that had already been measured. `«TODO: replace with the post-migration numbers.»`

Not measured: output quality. Every number here is speed. Whether the 27B model's answers are
worth ten times the wait over the 9B is a separate question.

## 7. Reproduce it

The harness is in `«REPO_URL»`. It is a handful of shell scripts around one Python load
generator, written for one machine; nothing in it is packaged.

**Check my numbers without a GPU.** The per-run summaries behind Tables 1 to 4 are committed
(`results-record/*-summary.jsonl`, `results-record/27b/`). These two commands rebuild the tables and
figures from them:

```
./report.sh results-record          # Tables 1-3: median-throughput run of each point
./report.sh results-record/27b      # Table 4
uv run plot.py results-record --out /tmp/figures
```

Table 5 (load time, memory, power) comes from the engine start logs and the once-a-second GPU
samples, which are not in the repository.

**Run it on your own card.** You need an NVIDIA GPU, Docker with the NVIDIA container runtime,
`nvidia-smi`, `uv`, `jq`, `bc` and `curl`.

1. Make the working directories. `engine.sh` reads models from `$ROOT` (default
   `~/scratch/gpu-benchmark`): `mkdir -p $ROOT/{hf,gguf,logs}`.
2. Download the models. `engine.sh` starts every container with `HF_HUB_OFFLINE=1`, so they must be
   on disk first:

   ```
   export HF_HOME=$ROOT/hf
   uvx --from huggingface_hub hf download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc
   uvx --from huggingface_hub hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
   uvx --from huggingface_hub hf download cyankiwi/Qwen3.5-9B-AWQ-4bit
   uvx --from huggingface_hub hf download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-BF16.gguf --local-dir $ROOT/gguf
   uvx --from huggingface_hub hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf --local-dir $ROOT/gguf
   sha256sum $ROOT/gguf/*.gguf
   ```

   The GGUF checksums should be `dc11be2ca4519954a3e4b013ef59497b5522209987d67891851113eda89619f1`
   (2B BF16) and `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8` (9B Q4_K_M).
   `engine.sh` asks for each model's `main` revision from the cache, so if a repository's `main`
   has moved since November 2026, download the revision above and point
   `$ROOT/hf/hub/models--<org>--<name>/refs/main` at it.
3. Fetch `bench.py`'s one dependency once while online: `uv run --with httpx python -c 'import httpx'`.
   `sweep.sh` runs `uv` offline so a network drop cannot fail a run halfway through the night.
4. Start one engine and sweep it. The extra JSON is what the run of record sent to vLLM, SGLang and
   llama.cpp (thinking off, full output length):

   ```
   ./engine.sh start vllm 2b-bf16
   DURATION=60 REPS=3 OUT=results ./sweep.sh vllm-2b-bf16 http://localhost:18000 m \
     '{"chat_template_kwargs":{"enable_thinking":false},"ignore_eos":true}'
   ./engine.sh stop
   ```

   `sweep.sh` defaults to 90 s per point; the run of record used 60. Engines are `vllm`, `sglang`
   and `llamacpp`; model keys are `2b-bf16`, `4b-bf16`, `9b-awq` and `9b-q4`. Extra engine flags go
   in `VLLM_ARGS`, `SGLANG_ARGS`, `LLAMACPP_ARGS`, `VLLM_MEM` and `SLOTS`.
5. `./report.sh results` prints the table; `uv run plot.py results` draws the figures.

`overnight.sh` is the exact sequence of configurations and flags behind the run of record, and
`xcheck.sh` is the GuideLLM cross-check (`CROSSCHECK.md`). Both, and `run27.sh` for the 27B, are a
record of what ran here rather than scripts to run as they are: they scale an Ollama deployment
in my Kubernetes cluster down and up with `kubectl` and point at its in-cluster address. To measure
your own Ollama, point `sweep.sh` at it with `'{"think":false,"reasoning_effort":"none"}'` as the
extra JSON.

## Checklist before publishing

- [x] Run-of-record numbers in every table.
- [x] Figures regenerated from the run of record.
- [x] Repetition spread stated.
- [x] 27B measurement.
- [x] GuideLLM cross-check row in section 3.
- [x] Hardware and model-file facts marked `«TODO»` confirmed.
- [ ] Reproduce the four llama.cpp dropped requests (probable keep-alive reuse; unproven).
- [x] Decision in section 6.
- [ ] README, then make the repository public.
