# gpu-serving-bench

A benchmark harness for LLM serving engines on one consumer GPU: vLLM, SGLang, llama.cpp and Ollama
serving the same Qwen3.5 models on a 12 GB RTX 4070, under a closed-loop load of 1 to 32 concurrent
requests. It is a handful of shell scripts around one Python load generator, written for one
machine; nothing in it is packaged. This is the harness and the raw results behind the field report
["I run my own AI at home on a gaming graphics card"](https://rynsy.com/blog/local-ai-on-a-12gb-card/) by Ryan Lindsey. The method, the full tables and where the comparison is not
fair are in the report.

Headline numbers from the run of record (output tokens/s, chat workload, about 200 tokens in and
256 out):

| | engine | concurrent | tokens/s | first token p50 |
|---|---|---|---|---|
| Qwen3.5-2B, same weights | vLLM 0.32.0 | 32 | 2,198 | 264 ms |
| | SGLang 0.5.23, tuned | 32 | 2,009 | 325 ms |
| | SGLang 0.5.23, defaults | 32 | 989 | 6.3 s |
| | llama.cpp (BF16 GGUF) | 32 | 890 | 436 ms |
| Qwen3.5-9B, 4-bit (different quantisations) | vLLM, AWQ | 8 | 453 | 451 ms |
| | llama.cpp, Q4_K_M | 8 | 304 | 813 ms |
| | Ollama, one request at a time | 8 | 73 | 24.8 s |

## Hardware it was written for

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070, 12 GB (driver 580.159.03) |
| Host | Intel Core i7-14700 (20 cores, 28 threads), 62 GB RAM, Linux 7.0, Docker 29.9.3 |

The model keys and memory settings in `engine.sh` and `overnight.sh` are sized for 12 GB. On a
smaller card the 4B and 9B configurations may not start.

## What is here

| file | what it does |
|---|---|
| `bench.py` | Load generator: N workers send streaming chat requests back to back to an OpenAI-compatible endpoint. Seeded, unique prompts; two workloads (`chat`, `triage`). Writes one JSON per point and prints a summary line. |
| `engine.sh` | `start <engine> <model-key>` / `stop`: runs vLLM, SGLang or llama.cpp as a Docker container named `bench` on `127.0.0.1:18000` and prints the load time. Image versions are pinned here. |
| `sweep.sh` | Both workloads across a list of concurrencies, several repetitions each, with GPU samples once a second. |
| `report.sh` | One table row per engine, workload and concurrency: the repetition with the median throughput. |
| `plot.py` | Throughput and time-to-first-token figures, median with min-max band. |
| `overnight.sh` | The run of record: every configuration and its flags, in order. |
| `run27.sh` | The 27B model through Ollama, with CPU load recorded. |
| `runswap.sh` | The 9B and 27B measured again through llama-swap (llama.cpp) after the host moved off Ollama. |
| `xcheck.sh`, `CROSSCHECK.md` | One point measured again with GuideLLM 0.8.1. |
| `results-record/` | Per-run summaries for every point in the report, the 27B run, the llama-swap run with its config, the cross-check and the figures. |

`overnight.sh`, `run27.sh`, `runswap.sh` and `xcheck.sh` are kept as the record of what ran. `overnight.sh` and `xcheck.sh` scale an Ollama deployment in a Kubernetes cluster down and up with
`kubectl`, and `run27.sh` queries it the same way. `overnight.sh` and `run27.sh` need `OLLAMA`, and
`runswap.sh` needs `SWAP`, set to the base URL of the server to measure. They will not run
elsewhere unchanged.

## The result files

`sweep.sh` appends one line of JSON per measured point to `<OUT>/<label>-summary.jsonl`: the label,
workload, concurrency, output tokens/s, time to first token and time per output token (p50, p90,
p99), request and error counts. One file per engine configuration. `report.sh` and `plot.py` read
nothing else, so these files are all you need to rebuild a table or to share a result.

`sweep.sh` also writes one JSON per point with the per-request detail and a `<label>-gpu.csv` of
once-a-second GPU samples. Those are not committed for the run of record (`results/` is ignored by
git); the summaries in `results-record/` are.

## Rebuild the tables

No GPU needed, only `jq` and, for the figures, `uv`:

```
./report.sh results-record          # 2B, 4B and 9B, every engine
./report.sh results-record/27b      # the 27B through Ollama
./report.sh results-record/swap     # 9B and 27B through llama-swap
uv run plot.py results-record --out /tmp/figures
```

## Run a sweep

You need an NVIDIA GPU, Docker with the NVIDIA container runtime, `nvidia-smi`, `uv`, `jq`, `bc`
and `curl`.

1. Make the working directories. `engine.sh` reads models from `$ROOT` (default
   `~/scratch/gpu-benchmark`) and writes the engine log there on `stop`:

   ```
   export ROOT=~/scratch/gpu-benchmark
   mkdir -p $ROOT/{hf,gguf,logs}
   ```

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
   `$ROOT/hf/hub/models--<org>--<name>/refs/main` at it. The revision of the 9B AWQ model used in
   the run of record was not recorded. `engine.sh` has no key for a 4B GGUF or the 27B.

3. Fetch `bench.py`'s one dependency once while online: `uv run --with httpx python -c 'import httpx'`.
   `sweep.sh` runs `uv` offline so a network drop cannot fail a run partway through.

4. Start one engine and sweep it. The extra JSON is what the run of record sent to vLLM, SGLang and
   llama.cpp (thinking off, full output length):

   ```
   ./engine.sh start vllm 2b-bf16
   DURATION=60 REPS=3 OUT=results ./sweep.sh vllm-2b-bf16 http://localhost:18000 m \
     '{"chat_template_kwargs":{"enable_thinking":false},"ignore_eos":true}'
   ./engine.sh stop
   ```

   `sweep.sh` defaults to 90 s per point; the run of record used 60. `CONC` sets the concurrency
   list (default `"1 2 4 8 16 32"`). Engines are `vllm`, `sglang` and `llamacpp`; model keys are
   `2b-bf16`, `4b-bf16`, `9b-awq` and `9b-q4`. Extra engine flags go in `VLLM_ARGS`, `SGLANG_ARGS`,
   `LLAMACPP_ARGS`, `VLLM_MEM` and `SLOTS`; the values the run of record used are in `overnight.sh`.

5. `./report.sh results` prints the table; `uv run plot.py results` draws the figures into
   `results/figures`.

To measure a server you already run, skip `engine.sh` and point `sweep.sh` at it:
`./sweep.sh <label> <base-url> <model-name> '<extra json>'`. For Ollama the run of record used
`'{"think":false,"reasoning_effort":"none"}'` as the extra JSON.

## Share your results

Numbers from other cards are welcome. Open an issue at
https://github.com/rynsy/gpu-serving-bench/issues with:

- the card's name and memory;
- the output of `./report.sh results`;
- the `results/*-summary.jsonl` files, attached (zip them if GitHub refuses the extension).

## License

MIT. See [LICENSE](LICENSE).
