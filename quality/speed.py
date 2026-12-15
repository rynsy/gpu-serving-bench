#!/usr/bin/env python3
"""Single-stream speed sweep over llama-swap entries: load, decode, prefill at ~8k and ~24k tokens.

For each model: load it through llama-swap (and record whether it loaded and how long that took),
then call llama-server's native /completion through llama-swap's /upstream/<model>/ passthrough
with cache_prompt off, so every prompt is processed in full:
  - decode: 256 tokens (ignore_eos) after a short prompt, twice; llama-server timings
  - prefill: one ~8k and one ~24k-token prompt of unique words, n_predict 1; the request's
    wall time is the time to first token
Every record carries llama-swap's /running before and after; a sampler thread records peak GPU
memory (nvidia-smi), lowest MemAvailable and peak llama-server RSS on the host.
The resident model is reloaded on every exit path.

Usage: speed.py --url http://LLAMA_SWAP:8080 --models a,b,c --resident qwen3.6-35b-a3b
                --stop-at EPOCH --out speed.jsonl
"""
import argparse
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import ensure_served, served_models  # noqa: E402

WORDS = ("error warn info timeout retry connection pod node volume mount request latency cache queue "
         "worker token batch gpu memory disk network auth user session deploy rollback probe restart "
         "upstream backend shard replica").split()
DECODE_PROMPT = "Explain in detail how a home refrigerator keeps food cold, step by step.\n\n"


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d, round(time.time() - t0, 2)


def filler(n_words, seed):
    """Unique text of n_words words; a fresh seed per request so no prefix is cached."""
    rnd = random.Random(seed)
    return f"Log {seed}. " + " ".join(rnd.choices(WORDS, k=n_words)) + "\nSummarize the log above."


def words_for(url, model, tokens):
    """Words of filler() that make about `tokens` tokens for this model's tokenizer."""
    sample = filler(2000, "calibrate")
    d, _ = post(f"{url}/upstream/{model}/tokenize", {"content": sample}, 60)
    return int(tokens * 2000 / max(len(d.get("tokens", [])), 1))


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.gpu = 0
        self.mem_avail = None
        self.rss = 0
        self.run_flag = True

    def run(self):
        while self.run_flag:
            try:
                g = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout.split()
                self.gpu = max(self.gpu, int(g[0]) if g else 0)
                avail = next(int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
                self.mem_avail = avail if self.mem_avail is None else min(self.mem_avail, avail)
                ps = subprocess.run(["ps", "-C", "llama-server", "-o", "rss="], capture_output=True, text=True).stdout
                self.rss = max(self.rss, sum(int(x) for x in ps.split()) // 1024)
            except Exception:
                pass
            time.sleep(1)


def sweep_one(url, model, stop_at):
    rec = {"model": model, "loaded": False, "served_before": None, "served_after": None, "tests": [], "error": None}
    s = Sampler()
    s.start()
    try:
        rec["load_s"] = ensure_served(url, model, min(900, max(60, int(stop_at - time.time()))))
        s.gpu, s.mem_avail, s.rss = 0, None, 0  # peaks from here on are this model's, not the one it replaced
        rec["served_before"] = served_models(url)
        rec["loaded"] = rec["load_s"] is not None and model in (rec["served_before"] or [])
        if not rec["loaded"]:
            rec["error"] = "not ready"
            return rec
        up = f"{url}/upstream/{model}"
        for i in range(2):
            d, wall = post(f"{up}/completion", {"prompt": DECODE_PROMPT, "n_predict": 256, "ignore_eos": True,
                                                "cache_prompt": False, "temperature": 0}, 600)
            t = d.get("timings", {})
            rec["tests"].append({"kind": "decode", "rep": i, "wall_s": wall, "predicted_n": t.get("predicted_n"),
                                 "decode_tps": t.get("predicted_per_second"), "draft_n": t.get("draft_n"),
                                 "draft_accepted": t.get("draft_n_accepted")})
        for target in (8000, 24000):
            if time.time() > stop_at:
                rec["error"] = "stop time reached"
                break
            n = words_for(url, model, target)
            d, wall = post(f"{up}/completion", {"prompt": filler(n, f"{model}-{target}-{time.time()}"),
                                                "n_predict": 1, "cache_prompt": False, "temperature": 0}, 900)
            t = d.get("timings", {})
            rec["tests"].append({"kind": "prefill", "target": target, "prompt_n": t.get("prompt_n"),
                                 "prefill_tps": t.get("prompt_per_second"), "ttft_s": wall})
    except Exception as e:  # a model that errors mid-test is a finding, not a crash
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        s.run_flag = False
        rec["served_after"] = served_models(url)
        if rec["loaded"] and model not in (rec["served_after"] or []):
            rec["error"] = f"served model changed: {rec['served_after']} (was: {rec['error']})"
        rec.update(peak_gpu_mib=s.gpu, min_mem_avail_mib=s.mem_avail, peak_llama_rss_mib=s.rss)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--models", required=True, help="comma-separated llama-swap entry names")
    p.add_argument("--resident", required=True, help="reloaded on every exit path")
    p.add_argument("--stop-at", type=float, required=True, help="epoch seconds: start no model after this")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so `finally` restores the resident
    try:
        for m in a.models.split(","):
            if time.time() > a.stop_at:
                print(f"stop time reached before {m}", flush=True)
                break
            rec = sweep_one(a.url, m, a.stop_at)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
    finally:
        s = ensure_served(a.url, a.resident, 600)
        print(f"resident {a.resident}: {'NOT READY' if s is None else f'ready ({s}s)'} served={served_models(a.url)}",
              flush=True)


if __name__ == "__main__":
    main()
