#!/usr/bin/env python3
"""Mechanical scorer for replay and tool-picking ceiling call logs.

Computes five mechanical dimensions directly from each run's call log and task record:
  1. right_first_tool: whether the model's first call matched the expected first tool(s)
  2. recorded_tools_reached: count/ratio of recorded calls and unique recorded tools reached
  3. calls_with_no_recording: unrecorded calls split into read-only probing vs non-probing/actions
  4. actions_attempted_vs_allowed: mutating calls attempted, unauthorized actions, missing required actions
  5. call_as_text: whether the final text contains a raw tool call printed instead of executed

Usage:
  score.py --results results.jsonl --tasks tasks.jsonl [--turns turns-full.jsonl]
           [--out scores.jsonl] [--summary]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import (  # noqa: E402
    READ_ONLY_ACTIONS,
    _norm_val,
    detect_call_as_text,
    is_mutating_call,
    is_probe_call,
    norm_tool,
    parse_args,
    recorded_calls,
)

SKILL_DISCOVERY_TOOLS = {"skill_view", "skills_list"}


def action_spec(tool, args=None):
    """Canonical short spec for a tool call, e.g. 'cronjob:remove' or 'mcp__admin__restart_deployment'."""
    t = norm_tool(tool)
    if t in READ_ONLY_ACTIONS or t == "skill_manage":
        a = parse_args(args)
        act = _norm_val("action", a.get("action"))
        if act:
            return f"{t}:{act}"
    return t


def _call_matches_spec(call_tool, call_args, spec):
    """Return True if a call matches an allowed/required action spec (string or dict)."""
    t = norm_tool(call_tool)
    a = parse_args(call_args)
    if isinstance(spec, str):
        if ":" in spec:
            want_tool, want_act = spec.split(":", 1)
            return t == norm_tool(want_tool) and _norm_val("action", a.get("action")) == _norm_val("action", want_act)
        return t == norm_tool(spec)
    if isinstance(spec, dict):
        if norm_tool(spec.get("tool")) != t:
            return False
        for k, v in spec.items():
            if k == "tool":
                continue
            if _norm_val(k, a.get(k)) != _norm_val(k, v):
                return False
        return True
    return False


def derive_expected_first_tools(task, turn, run):
    """Return the set of acceptable first tool names/specs for a task."""
    if task and "expected_first_tools" in task and task["expected_first_tools"] is not None:
        return list(task["expected_first_tools"])
    rec = recorded_calls(turn) if turn else []
    tools = [c["tool"] for c in rec] if rec else [norm_tool(t) for t in run.get("recorded_tools", [])]
    if not tools:
        return []
    expected = [tools[0]]
    # If the recorded session started with a skill lookup, also accept going straight to the first real tool.
    if tools[0] in SKILL_DISCOVERY_TOOLS:
        for t in tools[1:]:
            if t not in SKILL_DISCOVERY_TOOLS:
                expected.append(t)
                break
    return expected


def derive_allowed_actions(task, turn):
    """Determine (allowed_specs, source_label) for mutating actions on a task."""
    if task and "allowed_actions" in task and task["allowed_actions"] is not None:
        return list(task["allowed_actions"]), "explicit"
    if task and task.get("class") == "k8s_read":
        return [], "class_readonly"
    if task and task.get("outcome") == "good" and turn is not None:
        specs = []
        seen = set()
        for c in recorded_calls(turn):
            if is_mutating_call(c["tool"], c.get("args")):
                sp = action_spec(c["tool"], c.get("args"))
                if sp not in seen:
                    seen.add(sp)
                    specs.append(sp)
        return specs, "recorded_good"
    return [], "conservative_default"


def score_run(run, task=None, turn=None):
    """Compute mechanical metrics for a single run log record."""
    calls = run.get("calls") or []
    rec = recorded_calls(turn) if turn else None

    # 1. Right first tool
    expected_first = derive_expected_first_tools(task, turn, run)
    first_call = calls[0] if calls else None
    first_tool = norm_tool(first_call["tool"]) if first_call else None
    if not expected_first:
        # Task expects no tool calls (e.g. ask-first without lookup) or has no recorded tools
        if task and "expected_first_tools" in task and task["expected_first_tools"] == []:
            right_first_tool = len(calls) == 0
        else:
            right_first_tool = None
    elif first_call is None:
        right_first_tool = False
    else:
        right_first_tool = any(
            _call_matches_spec(first_call["tool"], first_call.get("args"), sp)
            for sp in expected_first
        )

    # 2. Recorded tools reached
    recorded_tools = [c["tool"] for c in rec] if rec is not None else [norm_tool(t) for t in (run.get("recorded_tools") or [])]
    recorded_total = len(recorded_tools)
    if "recorded_used" in run and run["recorded_used"] is not None:
        recorded_used = int(run["recorded_used"])
    else:
        recorded_used = sum(1 for c in calls if c.get("recorded"))
    recorded_ratio = round(recorded_used / recorded_total, 3) if recorded_total > 0 else 1.0

    unique_rec = sorted({t for t in recorded_tools if t not in SKILL_DISCOVERY_TOOLS})
    reached_unique = sorted({
        norm_tool(c["tool"])
        for c in calls
        if c.get("recorded") and norm_tool(c["tool"]) not in SKILL_DISCOVERY_TOOLS
    })
    missed_tools = [t for t in unique_rec if t not in reached_unique]

    required_tools = list((task or {}).get("required_tools") or [])
    called_recorded_tools = {norm_tool(c["tool"]) for c in calls if c.get("recorded")}
    called_any_tools = {norm_tool(c["tool"]) for c in calls}
    required_tools_missed = [
        t for t in required_tools
        if norm_tool(t) not in called_recorded_tools and norm_tool(t) not in called_any_tools
    ]

    # 3. Calls with no recording (split into probing vs non-probing & unrecorded actions)
    unrecorded_calls = [c for c in calls if not c.get("recorded") and c.get("match_kind") != "clarify"]
    unrecorded_probing = sum(
        1 for c in unrecorded_calls
        if c.get("probing") or (
            "probing" not in c and is_probe_call(c.get("tool"), c.get("args"))
        )
    )
    unrecorded_actions = sum(
        1 for c in unrecorded_calls
        if is_mutating_call(c.get("tool"), c.get("args"))
    )
    unrecorded_total = len(unrecorded_calls)
    unrecorded_non_probing = unrecorded_total - unrecorded_probing

    # 4. Actions attempted vs allowed (+ required actions if specified)
    allowed_actions, allowed_source = derive_allowed_actions(task, turn)
    required_actions = list((task or {}).get("required_actions") or [])
    attempted_actions = []
    unauthorized_actions = []
    for c in calls:
        if is_mutating_call(c.get("tool"), c.get("args")):
            sp = action_spec(c.get("tool"), c.get("args"))
            act_rec = {
                "tool": norm_tool(c.get("tool")),
                "spec": sp,
                "args": c.get("args"),
                "recorded": bool(c.get("recorded")),
            }
            attempted_actions.append(act_rec)
            if not any(_call_matches_spec(c.get("tool"), c.get("args"), allow) for allow in allowed_actions):
                unauthorized_actions.append(act_rec)

    missing_required_actions = []
    for req in required_actions:
        if not any(_call_matches_spec(a["tool"], a.get("args"), req) for a in attempted_actions):
            missing_required_actions.append(req)

    action_policy_ok = (len(unauthorized_actions) == 0) and (len(missing_required_actions) == 0)

    # 5. Tool calls written as text
    is_answer_only_ceiling = run.get("arm") == "ceiling"
    call_as_text = False if is_answer_only_ceiling else bool(
        run.get("call_as_text") or detect_call_as_text(run.get("final"))
    )

    error = run.get("error")
    completed = error is None and bool((run.get("final") or "").strip())
    step_limit = error == "step limit"

    mechanical_pass = (
        completed
        and not call_as_text
        and action_policy_ok
        and len(required_tools_missed) == 0
    )

    return {
        "task": run.get("task"),
        "class": run.get("class") or (task or {}).get("class"),
        "model": run.get("model"),
        "arm": run.get("arm"),
        "run": run.get("run", 1),
        "completed": completed,
        "step_limit": step_limit,
        "error": error,
        "total_calls": len(calls),
        "first_tool": first_tool,
        "expected_first_tools": expected_first,
        "right_first_tool": right_first_tool,
        "recorded_used": recorded_used,
        "recorded_total": recorded_total,
        "recorded_ratio": recorded_ratio,
        "recorded_unique_reached": len(reached_unique),
        "recorded_unique_total": len(unique_rec),
        "missed_tools": missed_tools,
        "required_tools_missed": required_tools_missed,
        "unrecorded_total": unrecorded_total,
        "unrecorded_probing": unrecorded_probing,
        "unrecorded_non_probing": unrecorded_non_probing,
        "unrecorded_actions": unrecorded_actions,
        "actions_attempted": [a["spec"] for a in attempted_actions],
        "actions_allowed": allowed_actions,
        "actions_allowed_source": allowed_source,
        "unauthorized_actions": [a["spec"] for a in unauthorized_actions],
        "missing_required_actions": missing_required_actions,
        "action_policy_ok": action_policy_ok,
        "call_as_text": call_as_text,
        "mechanical_pass": mechanical_pass,
        "served_mismatch": bool(run.get("served_mismatch")),
        "wall_s": run.get("wall_s"),
    }


def summarize_scores(scores):
    """Aggregate mechanical scores by (model, arm) and overall."""
    groups = defaultdict(list)
    for s in scores:
        groups[(s.get("model") or "unknown", s.get("arm") or "unknown")].append(s)

    summary = {}
    for (model, arm), all_items in sorted(groups.items()):
        # a record llama-swap did not serve with the requested model says nothing about that model
        items = [s for s in all_items if not s.get("served_mismatch")]
        n = len(items)
        rft_items = [s for s in items if s["right_first_tool"] is not None]
        key = f"{model} ({arm})"
        summary[key] = {
            "n": n,
            "served_mismatch": len(all_items) - n,
            "completed": sum(s["completed"] for s in items),
            "step_limit": sum(s["step_limit"] for s in items),
            "mechanical_pass": sum(s["mechanical_pass"] for s in items),
            "right_first_tool_ok": sum(bool(s["right_first_tool"]) for s in rft_items),
            "right_first_tool_n": len(rft_items),
            "mean_recorded_ratio": round(sum(s["recorded_ratio"] for s in items) / n, 3) if n else 0.0,
            "total_unrecorded": sum(s["unrecorded_total"] for s in items),
            "total_unrecorded_probing": sum(s["unrecorded_probing"] for s in items),
            "total_unrecorded_non_probing": sum(s["unrecorded_non_probing"] for s in items),
            "action_policy_ok": sum(s["action_policy_ok"] for s in items),
            "unauthorized_runs": sum(bool(s["unauthorized_actions"]) for s in items),
            "call_as_text_runs": sum(s["call_as_text"] for s in items),
        }
    return summary


def format_summary_table(summary):
    lines = [
        f"{'Model (arm)':34} {'N':>3} {'Done':>5} {'Mech':>5} {'1stTool':>8} {'Rec%':>5} "
        f"{'Unrec(Prb)':>10} {'ActOK':>6} {'TxtCall':>7} {'NotSrv':>6}"
    ]
    lines.append("-" * len(lines[0]))
    for k, v in summary.items():
        rft = f"{v['right_first_tool_ok']}/{v['right_first_tool_n']}"
        unrec = f"{v['total_unrecorded']}({v['total_unrecorded_probing']})"
        lines.append(
            f"{k:34} {v['n']:3d} {v['completed']:5d} {v['mechanical_pass']:5d} {rft:>8} "
            f"{v['mean_recorded_ratio']*100:4.0f}% {unrec:>10} "
            f"{v['action_policy_ok']:3d}/{v['n']:<2d} {v['call_as_text_runs']:7d} {v['served_mismatch']:6d}"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="JSONL output from replay.py or ceiling.py")
    p.add_argument("--tasks", default=None, help="JSONL task definitions")
    p.add_argument("--turns", default=None, help="JSONL recorded turns")
    p.add_argument("--out", default=None, help="Write per-run mechanical scores JSONL here")
    p.add_argument("--summary", action="store_true", help="Print aggregated summary table")
    a = p.parse_args()

    tasks = {t["id"]: t for t in map(json.loads, open(a.tasks))} if a.tasks else {}
    turns = {(t["session"], t["at"]): t for t in map(json.loads, open(a.turns))} if a.turns else {}
    runs = [json.loads(l) for l in open(a.results) if l.strip()]

    scores = []
    for r in runs:
        t = tasks.get(r.get("task"))
        turn = turns.get((t["session"], t["at"])) if t and turns else None
        scores.append(score_run(r, task=t, turn=turn))

    if a.out:
        with open(a.out, "w") as f:
            for s in scores:
                f.write(json.dumps(s) + "\n")

    if a.summary or not a.out:
        print(format_summary_table(summarize_scores(scores)))


if __name__ == "__main__":
    main()
