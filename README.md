# gpu-serving-bench

vLLM, SGLang, llama.cpp and Ollama serving the same Qwen3.5 models on one 12 GB RTX 4070, under a
closed-loop load of 1 to 32 concurrent requests. This is the harness and the raw results behind the
field report «REPORT_TITLE_AND_LINK» by «AUTHOR».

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

The method, the full tables, where the comparison is not fair, and what surprised me are in
[`docs/draft.md`](docs/draft.md).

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
| `xcheck.sh`, `CROSSCHECK.md` | One point measured again with GuideLLM 0.8.1. |
| `results-record/` | Per-run summaries for every point in the report, the 27B run, the cross-check and the figures. |

`overnight.sh`, `run27.sh` and `xcheck.sh` are kept as the record of what ran; they scale an Ollama
deployment in a Kubernetes cluster with `kubectl` and will not run elsewhere unchanged.

## Check the numbers

No GPU needed:

```
./report.sh results-record
./report.sh results-record/27b
uv run plot.py results-record --out /tmp/figures
```

## Run it

You need an NVIDIA GPU, Docker with the NVIDIA container runtime, `nvidia-smi`, `uv`, `jq`, `bc`
and `curl`. Models are downloaded ahead of time (the engines run offline); the download commands,
revisions and checksums are in section 7 of [`docs/draft.md`](docs/draft.md#7-reproduce-it).

```
./engine.sh start vllm 2b-bf16
DURATION=60 REPS=3 OUT=results ./sweep.sh vllm-2b-bf16 http://localhost:18000 m \
  '{"chat_template_kwargs":{"enable_thinking":false},"ignore_eos":true}'
./engine.sh stop
./report.sh results
```

## License

«LICENSE»
