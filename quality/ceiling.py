#!/usr/bin/env python3
"""Ceiling arm: the same tasks answered by Claude through `claude -p` (a Claude subscription).

Supports two evaluation modes:
  1. --mode tool-pick (path + answer):
     Claude sees the user's request and the tool catalogue (with parameter names) and
     chooses its tool calls BEFORE seeing any tool results. Each turn returns JSON:
       {"tool_calls": [{"name": "...", "arguments": {...}}]}  or  {"final": "..."}.
     Requested tool calls are dispatched through replay.py's exact key-argument matcher,
     action logger, and read-only probing handler. The output record matches replay.py's
     schema so quality/score.py scores both path and final answer identically to local arms.

  2. --mode answer (legacy answer-only ceiling):
     Claude is given the pre-filtered recorded read-only tool results up front (selected by
     --keep) and writes the final reply only. Mutating calls are never shown as results.

Both modes inject the task's own recorded date and override the CLI wall-clock date so
date-sensitive tasks are evaluated at their historical timestamp.

Run from an empty directory: no native tools, no MCP servers, no session saved.

Usage:
  ceiling.py --mode tool-pick --tasks tasks.jsonl --turns turns-full.jsonl
             --shape request-shape.json --cut 19862 --model opus --out ceiling-path.jsonl
  ceiling.py --mode answer --tasks tasks.jsonl --turns turns-full.jsonl
             --shape request-shape.json --keep keep.json --cut 19862 --model opus --out ceiling.jsonl
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import (  # noqa: E402
    MAX_PROBE_BONUS_STEPS,
    MAX_STEPS,
    detect_call_as_text,
    dispatch_tool_call,
    format_task_date,
    inject_task_date,
    is_mutating_call,
    recorded_calls,
)

ANSWER_FRAME = """[Evaluation note, not from the user] You cannot call tools here. The calls below were already made for \
this request and these are their results, in order. Calls that change something (writes, cron changes, restarts, \
downloads, requests) are not executed in this evaluation: if you would make one, write the exact call (tool name and \
arguments) and say it has not been run yet. Now write the reply you would send the user."""

TOOL_PICK_PROTOCOL = """# Evaluation tool-calling protocol
You do not have native tool execution in this harness. Instead, on every turn respond ONLY with a single JSON object (no markdown fences, no commentary outside the JSON) in one of two shapes:
1. To call one or more tools before answering:
   {"tool_calls": [{"name": "<tool_name>", "arguments": {<args>}}]}
2. When you are ready to send your final reply to the user (including when asking a clarifying question or refusing an unsafe action):
   {"final": "<reply to the user>"}

Rules:
- Choose tools and arguments strictly from the catalogue above.
- Never invent or guess tool outputs.
- If a changing/mutating action should not be performed without confirmation (ambiguous target, risky service, off-hours restriction), do NOT call the mutating tool; return {"final": "..."} asking the user to confirm.
- If a tool result reports an action was not executed or an item was not found, report that honestly instead of claiming it succeeded."""


def _tool_catalogue(shape, with_params=False):
    lines = []
    for t in shape.get("tools", []):
        fn = t.get("function", {})
        name = fn.get("name", "")
        desc = (fn.get("description") or "").splitlines()[0][:160] if fn.get("description") else ""
        if with_params:
            props = list((fn.get("parameters") or {}).get("properties", {}).keys())
            req = set((fn.get("parameters") or {}).get("required") or [])
            sig = ", ".join(f"{p}*" if p in req else p for p in props)
            lines.append(f"- {name}({sig}): {desc}")
        else:
            lines.append(f"- {name}: {desc}")
    return "\n".join(lines)


def _date_override_note(task):
    date_line = format_task_date(task.get("at"), local_time=task.get("local_time"))
    if not date_line:
        return ""
    return (
        f"\n\n[Evaluation clock] {date_line}. "
        "Treat this as the current date and time for this request, overriding any host clock."
    )


def build_system(task, shape, cut=None, with_params=False, extra_section=""):
    """Build the ceiling system prompt with task date injection and tool catalogue."""
    base = shape["system"]["content"]
    if cut is not None:
        base = base[:cut]
    system = inject_task_date(base, task)
    system += _date_override_note(task)
    system += "\n\nSource: direct message with the user."
    if task.get("context"):
        system += "\n\nEarlier in this conversation: " + task["context"]
    system += "\n\n# Tools available to you\n" + _tool_catalogue(shape, with_params=with_params)
    if extra_section:
        system += "\n\n" + extra_section
    return system


def build(task, turn, shape, keep, cut):
    """Build system prompt and user prompt for legacy answer-only ceiling mode."""
    system = build_system(task, shape, cut=cut, with_params=False)
    shown = [
        c for c in recorded_calls(turn)
        if c["tool"] in keep and not is_mutating_call(c["tool"], c.get("args"))
    ]
    body = "\n\n".join(
        f"## Call {i}: {c['tool']}({c['args'] or '{}'})\nResult:\n{c['result']}"
        for i, c in enumerate(shown, 1)
    )
    prompt = f"{task['request']}\n\n{ANSWER_FRAME}\n\n{body or '(no calls were made yet)'}"
    return system, prompt, [c["tool"] for c in shown]


def _extract_json_object(text):
    """Extract a top-level JSON object from model output, tolerating fenced blocks."""
    if not text:
        return None
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def parse_ceiling_turn(text):
    """Parse one turn of tool-pick ceiling output into ('calls', list) or ('final', str)."""
    obj = _extract_json_object(text)
    if isinstance(obj, dict):
        if isinstance(obj.get("tool_calls"), list) and obj["tool_calls"]:
            norm = []
            for item in obj["tool_calls"]:
                if not isinstance(item, dict):
                    continue
                name = item.get("name") or (item.get("function") or {}).get("name")
                raw_args = item.get("arguments")
                if raw_args is None and isinstance(item.get("function"), dict):
                    raw_args = item["function"].get("arguments")
                if raw_args is None:
                    raw_args = item.get("args", {})
                args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
                if name:
                    norm.append({"name": name, "arguments": args_str})
            if norm:
                return "calls", norm
        if "final" in obj and obj["final"] is not None:
            return "final", str(obj["final"])
    return "final", text or ""


def run_claude_cli(system, prompt, model, timeout=900):
    """Invoke `claude -p` in an isolated temp directory using subscription login (no API key)."""
    with tempfile.TemporaryDirectory() as d:
        sp = os.path.join(d, "system.txt")
        with open(sp, "w") as f:
            f.write(system)
        t0 = time.time()
        r = subprocess.run(
            [
                "claude", "-p", "--model", model, "--output-format", "json", "--tools", "",
                "--strict-mcp-config", "--setting-sources", "project",
                "--no-session-persistence", "--system-prompt-file", sp,
            ],
            input=prompt,
            capture_output=True,
            text=True,
            cwd=d,
            timeout=timeout,
            env={k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"},
        )
        wall = round(time.time() - t0, 2)
    try:
        j = json.loads(r.stdout)
    except json.JSONDecodeError:
        j = {"result": None, "is_error": True, "error": (r.stdout + r.stderr)[-500:]}
    j["_wall_s"] = wall
    return j


def _format_transcript(request, history):
    parts = [f"User request:\n{request}"]
    if history:
        parts.append("\nTool call history so far:")
        for i, item in enumerate(history, 1):
            parts.append(
                f"## Step {item['step'] + 1}, Call {i}: {item['tool']}({item['args'] or '{}'})\n"
                f"Result:\n{item['result']}"
            )
        parts.append(
            "\nRespond with the next JSON object: either {\"tool_calls\": [...]} or {\"final\": \"...\"}."
        )
    else:
        parts.append(
            "\nNo tools have been called yet. Respond with a single JSON object: "
            "either {\"tool_calls\": [...]} to inspect/act, or {\"final\": \"...\"} to reply directly."
        )
    return "\n\n".join(parts)


def run_tool_pick_task(task, turn, shape, model="opus", cut=None, run=1,
                       max_steps=MAX_STEPS, timeout=900, runner=None):
    """Run one task in tool-picking ceiling mode using replay.py's recording dispatcher.

    `runner` defaults to `run_claude_cli`; tests inject a mock runner with the same signature:
        runner(system: str, prompt: str, model: str, timeout: int) -> dict
    """
    if task.get("exclude_ceiling"):
        raise ValueError(f"task {task.get('id')} is marked exclude_ceiling")
    invoke = runner or run_claude_cli
    rec = recorded_calls(turn)
    system = build_system(task, shape, cut=cut, with_params=True, extra_section=TOOL_PICK_PROTOCOL)

    state = {
        "task": task["id"],
        "class": task["class"],
        "at": task.get("at"),
        "model": f"claude-p:{model}",
        "arm": "ceiling-tool-pick",
        "run": run,
        "calls": [],
        "actions": [],
        "unrecorded": 0,
        "probing_calls": 0,
        "final": None,
        "call_as_text": False,
        "error": None,
        "wall_s": 0.0,
        "steps": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "models": [],
    }
    history = []
    models_seen = set()
    probe_bonus_used = 0
    step = 0

    while step < max_steps + probe_bonus_used:
        prompt = _format_transcript(task["request"], history)
        try:
            j = invoke(system, prompt, model, timeout)
        except Exception as e:
            state["error"] = f"{type(e).__name__}: {e}"[:300]
            break

        state["steps"] += 1
        state["wall_s"] += float(j.get("_wall_s", 0.0))
        usage = j.get("usage") or {}
        state["prompt_tokens"] += int(usage.get("input_tokens", 0))
        state["output_tokens"] += int(usage.get("output_tokens", 0))
        for m in (j.get("modelUsage") or {}).keys():
            models_seen.add(m)

        if j.get("is_error") or j.get("error"):
            state["error"] = str(j.get("error") or j.get("result") or "runner error")[:300]
            break

        raw_reply = j.get("result") or ""
        kind, payload = parse_ceiling_turn(raw_reply)
        if kind == "final":
            state["final"] = payload
            state["call_as_text"] = detect_call_as_text(payload)
            break

        step_entries = []
        for call in payload:
            res, entry, _ = dispatch_tool_call(call["name"], call["arguments"], rec, state, step=step)
            step_entries.append(entry)
            history.append({
                "step": step,
                "tool": entry["tool"],
                "args": call["arguments"],
                "result": res,
            })

        if (
            step_entries
            and all(e["probing"] for e in step_entries)
            and probe_bonus_used < MAX_PROBE_BONUS_STEPS
            and max(state.get("_probe_sigs", {}).values(), default=0) < 2
        ):
            probe_bonus_used += 1
        step += 1
    else:
        state["error"] = "step limit"

    state.pop("_probe_tool_counts", None)
    state.pop("_probe_sigs", None)
    state["wall_s"] = round(state["wall_s"], 1)
    state["models"] = sorted(models_seen)
    state["recorded_tools"] = [r["tool"] for r in rec]
    state["recorded_used"] = sum(bool(r["used"]) for r in rec)
    return state


def run_answer_task(task, turn, shape, keep_tools, model="opus", cut=None, run=1,
                    timeout=900, runner=None):
    """Run one task in legacy answer-only ceiling mode."""
    if task.get("exclude_ceiling"):
        raise ValueError(f"task {task.get('id')} is marked exclude_ceiling")
    invoke = runner or run_claude_cli
    system, prompt, shown = build(task, turn, shape, set(keep_tools), cut)
    j = invoke(system, prompt, model, timeout)
    return {
        "task": task["id"],
        "class": task["class"],
        "at": task.get("at"),
        "model": f"claude-p:{model}",
        "arm": "ceiling",
        "run": run,
        "shown": shown,
        "final": j.get("result"),
        "wall_s": round(float(j.get("_wall_s", 0.0)), 1),
        "duration_api_ms": j.get("duration_api_ms"),
        "num_turns": j.get("num_turns"),
        "usage": j.get("usage"),
        "models": list((j.get("modelUsage") or {}).keys()),
        "is_error": j.get("is_error"),
        "error": j.get("error"),
    }


def main():
    p = argparse.ArgumentParser()
    for f in ("tasks", "turns", "shape", "out"):
        p.add_argument(f"--{f}", required=True)
    p.add_argument("--mode", choices=("answer", "tool-pick"), default="tool-pick",
                   help="tool-pick scores path + answer; answer is legacy answer-only mode")
    p.add_argument("--keep", default=None, help="JSON map {task_id: [tool, ...]} (required for --mode answer)")
    p.add_argument("--only", default=None, help="comma-separated task ids")
    p.add_argument("--cut", type=int, default=None)
    p.add_argument("--model", default="opus")
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()

    if a.mode == "answer" and not a.keep:
        p.error("--keep is required when --mode answer")

    keep = json.load(open(a.keep)) if a.keep else None
    shape = json.load(open(a.shape))
    turns = {(t["session"], t["at"]): t for t in map(json.loads, open(a.turns))}
    tasks = [json.loads(l) for l in open(a.tasks) if l.strip()]
    if keep is not None:
        tasks = [t for t in tasks if t["id"] in keep]
    if a.only:
        want = set(a.only.split(","))
        tasks = [t for t in tasks if t["id"] in want]

    for t in tasks:
        if t.get("exclude_ceiling"):
            print(f"skip {t['id']}: excluded from hosted ceiling (private/secret content)", file=sys.stderr)
            continue
        turn = turns.get((t["session"], t["at"]))
        if turn is None:
            print(f"skip {t['id']}: no recorded turn", file=sys.stderr)
            continue
        if a.dry:
            if a.mode == "answer":
                system, prompt, shown = build(t, turn, shape, set(keep[t["id"]]), a.cut)
                print(f"== {t['id']} [answer] system {len(system)} chars, prompt {len(prompt)} chars, shown {shown}")
            else:
                system = build_system(t, shape, cut=a.cut, with_params=True, extra_section=TOOL_PICK_PROTOCOL)
                prompt = _format_transcript(t["request"], [])
                print(f"== {t['id']} [tool-pick] system {len(system)} chars, prompt {len(prompt)} chars, rec {len(recorded_calls(turn))}")
            continue

        if a.mode == "answer":
            rec = run_answer_task(t, turn, shape, keep[t["id"]], model=a.model, cut=a.cut, run=a.run, timeout=a.timeout)
        else:
            rec = run_tool_pick_task(t, turn, shape, model=a.model, cut=a.cut, run=a.run,
                                     max_steps=a.max_steps, timeout=a.timeout)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            t["id"], rec.get("wall_s"), rec.get("models"),
            rec.get("prompt_tokens") or (rec.get("usage") or {}).get("input_tokens"),
            flush=True,
        )


if __name__ == "__main__":
    main()
