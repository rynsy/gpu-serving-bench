#!/usr/bin/env bash
# report.sh <results-dir>: one table row per engine/workload/concurrency (median across repetitions)
jq -rs 'group_by([.label,.workload,.concurrency]) | .[] | (sort_by(.output_tokens_per_s) | .[length/2|floor]) as $m
  | [$m.label,$m.workload,$m.concurrency,$m.output_tokens_per_s,$m.ttft_ms.p50,$m.ttft_ms.p99,$m.tpot_ms.p50,$m.tpot_ms.p99,([.[].errors]|add),length] | @tsv' "$1"/*-summary.jsonl \
 | sort -t$'\t' -k1,1 -k2,2 -k3,3n | (printf 'engine\tworkload\tconc\ttok/s\tttft_p50_ms\tttft_p99_ms\ttpot_p50_ms\ttpot_p99_ms\terrors\treps\n'; cat) | column -t -s$'\t'
