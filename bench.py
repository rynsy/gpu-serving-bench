#!/usr/bin/env python3
"""Closed-loop load generator for OpenAI-compatible chat endpoints.

N workers each send one streaming request after another for warmup+duration
seconds. Request i always carries the same prompt (seeded), so every engine
sees the same prompt sequence. Only requests that START inside the measurement
window are reported; throughput counts every output token that arrived inside
the window.

Run: uv run --with httpx bench.py --url http://localhost:18000 --model m \
        --workload chat --concurrency 8 --out results/x.json
"""
import argparse, asyncio, itertools, json, random, statistics, time
import httpx

WORDS = ("error warn info timeout retry connection pod node volume mount request "
         "latency cache queue worker token batch gpu memory disk network auth user "
         "session deploy rollback probe restart upstream backend shard replica").split()
SYSTEM = {
    "chat": "You are a concise, accurate assistant for a homelab operator. Answer in plain prose.",
    "triage": ("You are a log triage assistant. Read the log excerpt and report: the most "
               "likely root cause, the affected services, the first bad timestamp, and the "
               "single next command an operator should run. Be specific and quote log lines. ") * 6,
}
MAX_TOKENS = {"chat": 256, "triage": 200}


def prompt(workload: str, i: int) -> str:
    rnd = random.Random(f"{workload}-{i}")
    if workload == "chat":  # ~200 prompt tokens, unique per request
        topic = " ".join(rnd.choices(WORDS, k=12))
        return (f"Request {i}. Write a detailed runbook section, at least 400 words, about "
                f"diagnosing problems involving: {topic}. Cover symptoms, checks and fixes. "
                + " ".join(rnd.choices(WORDS, k=120)))
    lines = []  # ~3000 prompt tokens of unique synthetic log lines
    for n in range(62):
        lines.append(f"2026-11-12T{rnd.randrange(24):02d}:{rnd.randrange(60):02d}:{rnd.randrange(60):02d}Z "
                     f"{rnd.choice(['ERROR','WARN','INFO'])} svc-{rnd.randrange(40)} "
                     f"{' '.join(rnd.choices(WORDS, k=14))} code={rnd.randrange(600)}")
    return f"Incident {i}. Log excerpt:\n" + "\n".join(lines) + "\nWrite the triage report in detail."


async def one(client, args, i, t0):
    body = {
        "model": args.model, "stream": True, "temperature": 0,
        "max_tokens": MAX_TOKENS[args.workload],
        "stream_options": {"include_usage": True},
        "messages": [{"role": "system", "content": SYSTEM[args.workload]},
                     {"role": "user", "content": prompt(args.workload, i)}],
        **json.loads(args.extra),
    }
    rec = {"i": i, "start": time.perf_counter() - t0, "stamps": [], "err": None,
           "prompt_tokens": None, "completion_tokens": None, "reasoning_chunks": 0}
    try:
        async with client.stream("POST", args.url + "/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                rec["err"] = f"http {r.status_code}: {(await r.aread())[:200]!r}"
                return rec
            async for line in r.aiter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    rec["prompt_tokens"] = d["usage"].get("prompt_tokens")
                    rec["completion_tokens"] = d["usage"].get("completion_tokens")
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("reasoning_content") or delta.get("reasoning"):
                        rec["reasoning_chunks"] += 1
                        rec["stamps"].append(time.perf_counter() - t0)
                    elif delta.get("content"):
                        rec["stamps"].append(time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001 - record and keep the run going
        rec["err"] = f"{type(e).__name__}: {e}"
    rec["end"] = time.perf_counter() - t0
    return rec


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--workload", choices=list(SYSTEM), required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--duration", type=float, default=90); ap.add_argument("--warmup", type=float, default=15)
    ap.add_argument("--extra", default="{}", help="JSON merged into the request body")
    ap.add_argument("--offset", type=int, default=0, help="first prompt index (use a new one per repetition)")
    ap.add_argument("--out", required=True); ap.add_argument("--label", default="")
    args = ap.parse_args()

    counter = itertools.count(args.offset)
    recs, t0 = [], time.perf_counter()
    stop = args.warmup + args.duration
    limits = httpx.Limits(max_connections=args.concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600), limits=limits) as client:
        async def worker():
            while time.perf_counter() - t0 < stop:
                recs.append(await one(client, args, next(counter), t0))
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))

    w0, w1 = args.warmup, stop
    ok = [r for r in recs if not r["err"] and r["stamps"] and w0 <= r["start"] < w1]
    # ponytail: one stamp per SSE chunk, scaled to tokens by usage; exact if the server sends one token per chunk
    win_tokens = 0.0
    for r in recs:
        if r["err"] or not r["stamps"] or not r["completion_tokens"]:
            continue
        per = r["completion_tokens"] / len(r["stamps"])
        win_tokens += per * sum(1 for s in r["stamps"] if w0 <= s < w1)
    ttft = [r["stamps"][0] - r["start"] for r in ok]
    tpot = [(r["stamps"][-1] - r["stamps"][0]) / (r["completion_tokens"] - 1)
            for r in ok if (r["completion_tokens"] or 0) > 1]
    e2e = [r["end"] - r["start"] for r in ok]
    summary = {
        "label": args.label, "workload": args.workload, "concurrency": args.concurrency,
        "duration_s": args.duration, "warmup_s": args.warmup,
        "requests_measured": len(ok), "errors": sum(1 for r in recs if r["err"]),
        "first_error": next((r["err"] for r in recs if r["err"]), None),
        "output_tokens_per_s": round(win_tokens / args.duration, 1),
        "requests_per_s": round(sum(1 for r in ok if r["end"] < w1) / args.duration, 3),
        "ttft_ms": {k: round(pct(ttft, p) * 1000, 1) if ttft else None for k, p in (("p50", 50), ("p90", 90), ("p99", 99))},
        "tpot_ms": {k: round(pct(tpot, p) * 1000, 2) if tpot else None for k, p in (("p50", 50), ("p90", 90), ("p99", 99))},
        "e2e_s": {k: round(pct(e2e, p), 2) if e2e else None for k, p in (("p50", 50), ("p99", 99))},
        "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in ok if r["prompt_tokens"]), 1) if any(r["prompt_tokens"] for r in ok) else None,
        "completion_tokens_mean": round(statistics.mean(r["completion_tokens"] for r in ok if r["completion_tokens"]), 1) if any(r["completion_tokens"] for r in ok) else None,
        "reasoning_chunks": sum(r["reasoning_chunks"] for r in recs),
    }
    for r in recs:  # keep raw records small: first/last stamp and chunk count
        r["chunks"] = len(r["stamps"]); r["first"] = r["stamps"][0] if r["stamps"] else None
        r["last"] = r["stamps"][-1] if r["stamps"] else None; del r["stamps"]
    json.dump({"summary": summary, "args": vars(args), "requests": recs}, open(args.out, "w"))
    print(json.dumps(summary))

if __name__ == "__main__":
    asyncio.run(main())
