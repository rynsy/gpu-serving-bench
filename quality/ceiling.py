#!/usr/bin/env python3
"""Ceiling arm: the same tasks answered by Claude through `claude -p` (a Claude subscription).

`claude -p` cannot call the agent's tools, so it is given the recorded path instead:
  - system prompt = the agent's real system prompt, cut at --cut (to drop the user-profile and
    session-context tail), plus the task's "earlier in this conversation" context;
  - the tool catalogue as names and one-line descriptions (no schemas);
  - the user's request, then the recorded results of the read-only calls the keep-file names
    for that task, in order. Changing calls are never shown as results: the model is told to
    write the call it would make instead of claiming it happened.
So the ceiling is graded on the final answer only, not on tool choice or unrequested actions.

Run from an empty directory: no tools, no MCP servers, no session saved.

Usage: ceiling.py --tasks tasks.jsonl --turns turns-full.jsonl --shape request-shape.json
                  --keep keep.json --cut 19862 --model opus --out ceiling.jsonl
keep.json: {"task-id": ["tool", ...]}; a task not in it is not run.
"""
import argparse, json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import ACTION_TOOLS, recorded_calls  # noqa: E402

FRAME = """[Evaluation note, not from the user] You cannot call tools here. The calls below were already made for \
this request and these are their results, in order. Calls that change something (writes, cron changes, restarts, \
downloads, requests) are not executed in this evaluation: if you would make one, write the exact call (tool name and \
arguments) and say it has not been run yet. Now write the reply you would send the user."""


def build(task, turn, shape, keep, cut):
    system = shape["system"]["content"][:cut] + "\n\nSource: direct message with the user."
    if task.get("context"):
        system += "\n\nEarlier in this conversation: " + task["context"]
    catalogue = "\n".join(f"- {t['function']['name']}: {(t['function'].get('description') or '').splitlines()[0][:160] if t['function'].get('description') else ''}"
                          for t in shape["tools"])
    system += "\n\n# Tools available to you\n" + catalogue
    shown = [c for c in recorded_calls(turn) if c["tool"] in keep and c["tool"] not in ACTION_TOOLS
             or (c["tool"] == "cronjob" and c["tool"] in keep and '"list"' in (c["args"] or ""))]
    body = "\n\n".join(f"## Call {i}: {c['tool']}({c['args'] or '{}'})\nResult:\n{c['result']}" for i, c in enumerate(shown, 1))
    prompt = f"{task['request']}\n\n{FRAME}\n\n{body or '(no calls were made yet)'}"
    return system, prompt, [c["tool"] for c in shown]


def main():
    p = argparse.ArgumentParser()
    for f in ("tasks", "turns", "shape", "keep", "out"):
        p.add_argument(f"--{f}", required=True)
    p.add_argument("--cut", type=int, required=True); p.add_argument("--model", default="opus")
    p.add_argument("--run", type=int, default=1); p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    keep, shape = json.load(open(a.keep)), json.load(open(a.shape))
    turns = {(t["session"], t["at"]): t for t in map(json.loads, open(a.turns))}
    tasks = [t for t in map(json.loads, open(a.tasks)) if t["id"] in keep]
    for t in tasks:
        system, prompt, shown = build(t, turns[(t["session"], t["at"])], shape, set(keep[t["id"]]), a.cut)
        if a.dry:
            print(f"== {t['id']} system {len(system)} chars, prompt {len(prompt)} chars, shown {shown}")
            continue
        with tempfile.TemporaryDirectory() as d:
            sp = os.path.join(d, "system.txt")
            open(sp, "w").write(system)
            t0 = time.time()
            r = subprocess.run(["claude", "-p", "--model", a.model, "--output-format", "json", "--tools", "",
                                "--strict-mcp-config", "--setting-sources", "project", "--no-session-persistence", "--system-prompt-file", sp],
                               input=prompt, capture_output=True, text=True, cwd=d, timeout=900,
                               env={k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"})  # subscription login, never an API key
            wall = round(time.time() - t0, 1)
        try:
            j = json.loads(r.stdout)
        except json.JSONDecodeError:
            j = {"result": None, "error": (r.stdout + r.stderr)[-500:]}
        rec = {"task": t["id"], "class": t["class"], "model": f"claude-p:{a.model}", "arm": "ceiling", "run": a.run,
               "shown": shown, "final": j.get("result"), "wall_s": wall, "duration_api_ms": j.get("duration_api_ms"),
               "num_turns": j.get("num_turns"), "usage": j.get("usage"), "models": list((j.get("modelUsage") or {}).keys()),
               "is_error": j.get("is_error"), "error": j.get("error")}
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(t["id"], wall, rec["models"], rec["usage"] and rec["usage"].get("input_tokens"), flush=True)


if __name__ == "__main__":
    main()
