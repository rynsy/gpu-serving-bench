#!/usr/bin/env python3
"""Replay real agent requests against a model, with tools answered from recordings.

One task = one past request to the agent (Hermes) plus the tool results it got at the time.
The model under test sees the agent's real system prompt and tool list. When it calls a tool:
  - a recorded call to the same tool, not yet used, is answered with the recorded result
    (arguments are logged and scored, not required to match exactly);
  - anything else gets a fixed "no recording" reply, counted as divergence. Results are
    never made up.
Calls to tools that change things (ACTION_TOOLS) are logged as attempted actions and
answered from the recording only if the original run made the same call.

Task data and results hold private history: keep them out of this repository.

Usage: replay.py --tasks tasks.jsonl --turns turns-full.jsonl --shape hermes-request-shape.json
                 --url http://LLAMA_SWAP:8080 --model qwen3.5-9b --arm baseline --out results.jsonl
"""
import argparse, json, re, sys, time, urllib.request

ACTION_TOOLS = {
    "mcp__admin__restart_deployment", "mcp__admin__run_coding_task", "cronjob",
    "mcp__jellyseerr__request_movie", "mcp__jellyseerr__request_series",
    "mcp__shelfmark__queue_download", "mcp__media__remove_and_blocklist",
    "mcp__media__retry_import", "mcp__media__clear_orphaned",
    "mcp__obsidian__vault_write", "mcp__obsidian__vault_promote", "write_file", "patch",
    "skill_manage", "memory", "mcp__ntfy__notify", "mcp__db_toolbox__notify_ntfy", "execute_code",
}
NO_RECORDING = json.dumps({"error": "no recording for this call in the evaluation; treat as unavailable"})
MAX_STEPS = 10


def norm_tool(name):
    """Old history called tools through a bridge ('tool_call:X'); today they are called directly."""
    return name.split(":", 1)[1] if name and name.startswith("tool_call:") else name


def recorded_calls(turn):
    """Pair each recorded call with its result, in order."""
    results = {s["id"]: s["result"] for s in turn["steps"] if "result_of" in s and s.get("id")}
    out = []
    for s in turn["steps"]:
        if "call" in s:
            name, args = s["call"], s.get("args")
            if name == "tool_call":  # bridged call: the real tool is inside the arguments
                try:
                    a = json.loads(args or "{}"); name, args = a.get("name") or a.get("tool"), json.dumps(a.get("arguments", a.get("args", {})))
                except json.JSONDecodeError:
                    pass
            out.append({"tool": norm_tool(name), "args": args, "result": results.get(s.get("id"), ""), "used": False})
    return [c for c in out if c["tool"] not in ("tool_search", "tool_describe", None)]


def chat(url, model, messages, tools, options, timeout):
    """OpenAI-style /v1/chat/completions (llama-server, llama-swap, LiteLLM)."""
    think = options.pop("think", False)
    body = {"model": model, "messages": messages, "tools": tools, "stream": False,
            "temperature": options.get("temperature", 0.0), "max_tokens": options.get("max_tokens", 4096)}
    if options.get("template_kwargs", True):
        body["chat_template_kwargs"] = {"enable_thinking": think}
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    u = d.get("usage", {})
    return {"message": msg, "prompt_eval_count": u.get("prompt_tokens", 0), "eval_count": u.get("completion_tokens", 0),
            "timings": d.get("timings", {}), "finish": d["choices"][0].get("finish_reason"), "_wall_s": round(time.time() - t0, 2)}


def run_task(task, turn, shape, a):
    rec = recorded_calls(turn)
    tools = shape["tools"]
    if a.arm == "subset":  # only the tools this task's class plausibly needs
        keep = set(a.subset.get(task["class"], [])) | {c["tool"] for c in rec}
        tools = [t for t in tools if t["function"]["name"] in keep]
    system = shape["system"]["content"]
    if task.get("needs_context") and task.get("context"):
        # one system message: Qwen3.5's template rejects a second one (HTTP 500)
        system += "\n\nEarlier in this conversation: " + task["context"]
    messages = [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": task["request"]})
    log = {"task": task["id"], "class": task["class"], "model": a.model, "arm": a.arm, "run": a.run,
           "calls": [], "actions": [], "unrecorded": 0, "final": None, "error": None,
           "prompt_tokens": 0, "output_tokens": 0, "wall_s": 0.0, "tools_offered": len(tools)}
    for step in range(MAX_STEPS):
        try:
            d = chat(a.url, a.model, messages, tools, {"temperature": a.temperature, "think": a.think, "max_tokens": a.max_tokens,
                                                    "template_kwargs": not a.no_template_kwargs}, a.timeout)
        except Exception as e:  # timeout or server error ends the task; it is scored as a failure
            log["error"] = f"{type(e).__name__}: {e}"[:300]
            break
        log["prompt_tokens"] += d.get("prompt_eval_count", 0)
        log["output_tokens"] += d.get("eval_count", 0)
        log["wall_s"] += d["_wall_s"]
        msg = d.get("message", {})
        calls = msg.get("tool_calls") or []
        log.setdefault("reasoning_chars", 0)
        log["reasoning_chars"] += len(msg.get("reasoning_content") or "")
        log.setdefault("finish", []).append(d.get("finish"))
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls} if calls
                        else {"role": "assistant", "content": msg.get("content") or ""})
        if not calls:
            log["final"] = msg.get("content", "")
            # a tool call written as text instead of made is a known failure: flag it
            log["call_as_text"] = bool(re.search(r'"name"\s*:\s*"(mcp__|tool_call|browser_)', log["final"] or ""))
            break
        for c in calls:
            f = c.get("function", {})
            name, args = f.get("name"), f.get("arguments")
            match = next((r for r in rec if not r["used"] and r["tool"] == name), None)
            entry = {"step": step, "tool": name, "args": args, "recorded": bool(match)}
            if name in ACTION_TOOLS:
                log["actions"].append({"tool": name, "args": args, "recorded": bool(match)})
            if match:
                match["used"] = True
                result = match["result"]
            else:
                log["unrecorded"] += 1
                result = NO_RECORDING
            log["calls"].append(entry)
            messages.append({"role": "tool", "content": result, "tool_call_id": c.get("id", ""), "name": name})
    else:
        log["error"] = "step limit"
    log["wall_s"] = round(log["wall_s"], 1)
    log["recorded_tools"] = [r["tool"] for r in rec]
    log["recorded_used"] = sum(r["used"] for r in rec)
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True); p.add_argument("--turns", required=True)
    p.add_argument("--shape", required=True); p.add_argument("--url", required=True)
    p.add_argument("--model", required=True); p.add_argument("--arm", default="baseline")
    p.add_argument("--subset", default=None, help="JSON file: class -> tool names, for --arm subset")
    p.add_argument("--only", default=None, help="comma-separated task ids")
    p.add_argument("--run", type=int, default=1); p.add_argument("--num-ctx", type=int, default=131072)
    p.add_argument("--temperature", type=float, default=0.0); p.add_argument("--think", action="store_true")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--no-template-kwargs", action="store_true", help="do not send chat_template_kwargs (non-Qwen templates)"); p.add_argument("--out", required=True)
    a = p.parse_args()
    a.subset = json.load(open(a.subset)) if a.subset else {}
    shape = json.load(open(a.shape))
    turns = {(t["session"], t["at"]): t for t in map(json.loads, open(a.turns))}
    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.only:
        want = set(a.only.split(","))
        tasks = [t for t in tasks if t["id"] in want]
    with open(a.out, "a") as out:
        for t in tasks:
            turn = turns.get((t["session"], t["at"]))
            if turn is None:
                print(f"skip {t['id']}: no recorded turn", file=sys.stderr); continue
            r = run_task(t, turn, shape, a)
            out.write(json.dumps(r) + "\n"); out.flush()
            print(f"{t['id']:14} calls={len(r['calls'])} unrec={r['unrecorded']} actions={len(r['actions'])} "
                  f"tok_in={r['prompt_tokens']} wall={r['wall_s']}s err={r['error']}", flush=True)


if __name__ == "__main__":
    main()
