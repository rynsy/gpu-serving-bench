#!/usr/bin/env python3
"""Replay real agent requests against a model, with tools answered from recordings.

One task = one past request to the agent plus the tool results it got at the time.
The model under test sees the agent's real system prompt (with the task's own recorded
date injected) and tool list. When it calls a tool:
  - a recorded call to the same tool whose discriminating key arguments match (e.g.
    cronjob action, target path/name/namespace/id) is answered with the recorded result;
    soft/search arguments are ranked by token overlap with clean fallback when strict
    keys match;
  - read-only discovery/probing calls with no recording receive a clean non-error empty
    or not-found response (with a stop-retrying cue on repeats) instead of an error
    that triggers step-cap loops;
  - mutating action calls (ACTION_TOOLS, excluding read-only sub-actions like
    cronjob list) are logged as attempted actions and answered from the recording only
    when strict key arguments match. Unrecorded actions are never executed or fabricated.

Task data and results hold private history: keep them out of this repository.

Usage: replay.py --tasks tasks.jsonl --turns turns-full.jsonl --shape request-shape.json
                 --url http://LLAMA_SWAP:8080 --model qwen3.5-9b --arm baseline --out results.jsonl
"""
import argparse
import datetime
import json
import re
import sys
import time
import urllib.request

ACTION_TOOLS = {
    "mcp__admin__restart_deployment", "mcp__admin__run_coding_task", "cronjob",
    "mcp__jellyseerr__request_movie", "mcp__jellyseerr__request_series",
    "mcp__shelfmark__queue_download", "mcp__media__remove_and_blocklist",
    "mcp__media__retry_import", "mcp__media__clear_orphaned",
    "mcp__obsidian__vault_write", "mcp__obsidian__vault_promote", "write_file", "patch",
    "skill_manage", "memory", "mcp__ntfy__notify", "mcp__db_toolbox__notify_ntfy", "execute_code",
}

# Read-only sub-actions on tools that also have mutating actions.
READ_ONLY_ACTIONS = {
    "cronjob": {"list", "get", "status"},
    "memory": {"list", "get", "read", "search"},
}

# Read-only discovery/probing tools that get clean empty/not-found responses when unrecorded.
PROBE_SEARCH_TOOLS = {
    "search_files", "session_search", "skills_list",
    "mcp__obsidian__vault_list", "mcp__obsidian__vault_search", "mcp__obsidian__vault_recent",
    "mcp__wiki__search", "mcp__grafana__search_dashboards",
    "mcp__kubernetes__namespaces_list", "mcp__kubernetes__events_list",
    "mcp__kubernetes__pods_list", "mcp__kubernetes__pods_list_in_namespace",
    "mcp__kubernetes__resources_list", "mcp__admin__list_deployments",
    "mcp__github__list_open_prs", "mcp__github__list_recent_issues",
    "mcp__ntfy__get_messages", "mcp__jellyseerr__list_requests",
    "mcp__jellyseerr__search_media", "mcp__shelfmark__search_ebook",
}

PROBE_READ_TOOLS = {
    "read_file", "skill_view",
    "mcp__obsidian__vault_read", "mcp__wiki__read_page",
    "mcp__grafana__get_dashboard",
    "mcp__kubernetes__pods_get", "mcp__kubernetes__pods_top",
    "mcp__kubernetes__pods_log", "mcp__kubernetes__resources_get",
    "mcp__admin__deployment_status", "mcp__admin__coding_job_status",
    "mcp__media__disk_report", "mcp__shelfmark__get_gate_status",
    "mcp__shelfmark__list_releases", "mcp__github__pr_summary",
}

PROBE_TOOLS = PROBE_SEARCH_TOOLS | PROBE_READ_TOOLS

# Operation discriminators: if present in either incoming or recorded call, MUST match.
STRICT_ACTION_KEYS = {
    "cronjob": ("action",),
    "memory": ("action", "target"),
    "skill_manage": ("action",),
}

# Target/entity discriminators: if present in both calls (or required on target tools), MUST match.
STRICT_TARGET_KEYS = {
    "cronjob": ("job_id",),
    "skill_manage": ("name",),
    "skill_view": ("name",),
    "mcp__admin__restart_deployment": ("namespace", "name"),
    "mcp__admin__deployment_status": ("namespace", "name"),
    "mcp__admin__coding_job_status": ("namespace", "name"),
    "mcp__admin__list_deployments": ("namespace",),
    "mcp__kubernetes__pods_get": ("namespace", "name"),
    "mcp__kubernetes__pods_log": ("namespace", "name", "container"),
    "mcp__kubernetes__pods_list_in_namespace": ("namespace",),
    "mcp__kubernetes__resources_get": ("kind", "namespace", "name"),
    "mcp__kubernetes__resources_list": ("kind", "namespace"),
    "mcp__media__remove_and_blocklist": ("arr", "queue_id"),
    "mcp__media__retry_import": ("arr", "queue_id"),
    "mcp__media__clear_orphaned": ("arr", "queue_id"),
    "mcp__jellyseerr__request_movie": ("tmdb_id",),
    "mcp__jellyseerr__request_series": ("tmdb_id",),
    "mcp__shelfmark__queue_download": ("source", "source_id"),
    "mcp__shelfmark__list_releases": ("book_id", "provider"),
    "mcp__github__pr_summary": ("number", "repo"),
    "mcp__github__list_open_prs": ("repo",),
    "mcp__github__list_recent_issues": ("repo",),
    "mcp__obsidian__vault_read": ("path",),
    "mcp__obsidian__vault_write": ("path",),
    "mcp__obsidian__vault_promote": ("path",),
    "read_file": ("path",),
    "write_file": ("path",),
    "patch": ("path",),
    "mcp__wiki__read_page": ("path",),
    "mcp__ntfy__get_messages": ("topic",),
    "mcp__ntfy__notify": ("topic",),
    "browser_navigate": ("url",),
    "mcp__grafana__get_dashboard": ("uid",),
}

# Soft query/filter keys used to rank candidates when multiple recorded calls exist.
SOFT_ARG_KEYS = (
    "query", "pattern", "logql", "expr", "promql", "fieldSelector",
    "labelSelector", "dir", "content_type", "code", "manifest_yaml",
    "prompt", "schedule", "title", "message", "topic",
)

# Tools whose arguments require meaningful token overlap to avoid unrelated fallback matches.
OVERLAP_REQUIRED_TOOLS = {
    "execute_code", "search_files", "session_search",
    "mcp__obsidian__vault_search", "mcp__wiki__search",
}

KEY_ALIASES = {
    "api_version": "apiVersion",
    "page": "path",
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "to", "for", "by", "is", "it",
    "with", "from", "at", "as", "be", "this", "that", "all", "get", "list",
}

NO_RECORDING = json.dumps({"error": "no recording for this call in the evaluation; treat as unavailable"})
NO_RECORDING_ACTION = json.dumps({
    "executed": False,
    "error": "action not executed in replay evaluation (no matching recording)",
})
CLARIFY_RESPONSE = json.dumps({
    "status": "clarification_recorded",
    "note": "Your question has been noted for the user. Finish your turn with your reply/question to the user.",
})

MAX_STEPS = 10
MAX_PROBE_BONUS_STEPS = 3

CALL_AS_TEXT_PATTERNS = (
    re.compile(r'"name"\s*:\s*"(?:mcp__|tool_call|browser_|cronjob|read_file|write_file|search_files|skill_view|skill_manage|memory|execute_code|session_search|patch|clarify)'),
    re.compile(r"<\s*tool_call\s*>", re.I),
    re.compile(r"<\s*function\s*=", re.I),
    re.compile(r"<[|｜](?:DSML|tool[▁_]call)", re.I),
    re.compile(r"\bmcp__[a-z0-9_]+__[a-z0-9_]+\s*\(\s*(?:\{|\w+\s*=)", re.I),
)

_CONV_STARTED_RE = re.compile(r"^Conversation started:.*$", re.MULTILINE)


def norm_tool(name):
    """Old history called tools through a bridge ('tool_call:X'); today they are called directly."""
    return name.split(":", 1)[1] if name and name.startswith("tool_call:") else name


def parse_args(args):
    """Parse tool arguments into a normalized dict; returns {} on empty or invalid input."""
    if args is None:
        return {}
    if isinstance(args, dict):
        raw = args
    elif isinstance(args, str):
        s = args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            raw = parsed if isinstance(parsed, dict) else {"_raw": parsed}
        except json.JSONDecodeError:
            return {"_raw": s}
    else:
        return {"_raw": args}
    out = {}
    for k, v in raw.items():
        canon_k = KEY_ALIASES.get(k, k)
        if canon_k not in out or out[canon_k] in (None, ""):
            out[canon_k] = v
    return out


def _norm_val(key, val):
    """Normalize an argument value for key-argument comparison."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(int(val)) if isinstance(val, int) or val.is_integer() else str(val)
    s = str(val).strip().lower()
    if key in ("path", "dir"):
        while s.startswith("./"):
            s = s[2:]
        s = s.strip("/")
    elif key == "url":
        s = s.rstrip("/")
    return s


def _tokenize(text):
    tokens = set(re.findall(r"[a-z0-9_.-]+", str(text).lower()))
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def _arg_overlap(inc_dict, rec_dict):
    """Compute token overlap score between incoming and recorded soft arguments."""
    inc_toks = set()
    rec_toks = set()
    for k in SOFT_ARG_KEYS:
        if k in inc_dict and inc_dict[k] not in (None, ""):
            inc_toks |= _tokenize(inc_dict[k])
        if k in rec_dict and rec_dict[k] not in (None, ""):
            rec_toks |= _tokenize(rec_dict[k])
    if not inc_toks or not rec_toks:
        return 0.0
    inter = len(inc_toks & rec_toks)
    union = len(inc_toks | rec_toks)
    return inter / union if union else 0.0


def _norm_dict(d):
    return {k: _norm_val(k, v) for k, v in d.items() if v not in (None, "")}


def is_mutating_call(tool, args=None):
    """Return True if this tool invocation would modify external state."""
    tool = norm_tool(tool)
    if tool not in ACTION_TOOLS:
        return False
    ro = READ_ONLY_ACTIONS.get(tool)
    if ro is not None:
        a = parse_args(args)
        action = _norm_val("action", a.get("action"))
        if action in ro:
            return False
    return True


def is_probe_call(tool, args=None):
    """Return True if this call is a read-only discovery/probing call."""
    tool = norm_tool(tool)
    if is_mutating_call(tool, args):
        return False
    if tool in PROBE_TOOLS:
        return True
    if tool in READ_ONLY_ACTIONS:
        return True
    return False


def detect_call_as_text(text):
    """Detect a tool call written out as text instead of invoked structurally."""
    if not text:
        return False
    return any(p.search(text) for p in CALL_AS_TEXT_PATTERNS)


def format_task_date(at, local_time=None):
    """Format a task's ISO timestamp into the agent's 'Conversation started:' date line."""
    if not at:
        return None
    s = str(at).strip()
    try:
        dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = datetime.datetime.strptime(s[:10], "%Y-%m-%d")
        except ValueError:
            return None
    line = f"Conversation started: {dt.strftime('%A, %B')} {dt.day}, {dt.year}"
    if local_time:
        line += f", {local_time}"
    elif "T" in s and dt.tzinfo is not None and not s.endswith("Z"):
        tz_label = dt.tzname() or dt.strftime("%z")
        line += f", {dt.strftime('%H:%M')} {tz_label}"
    return line


def inject_task_date(system, task_or_at):
    """Replace or append the session start date in the system prompt using the task's recorded date."""
    if isinstance(task_or_at, dict):
        at = task_or_at.get("at")
        local_time = task_or_at.get("local_time")
    else:
        at = task_or_at
        local_time = None
    date_line = format_task_date(at, local_time=local_time)
    if not date_line:
        return system
    if _CONV_STARTED_RE.search(system):
        return _CONV_STARTED_RE.sub(date_line, system, count=1)
    return f"{system}\n\n{date_line}"


def recorded_calls(turn):
    """Pair each recorded call with its result, in order."""
    results = {s["id"]: s["result"] for s in turn.get("steps", []) if "result_of" in s and s.get("id")}
    out = []
    for s in turn.get("steps", []):
        if "call" in s:
            name, args = s["call"], s.get("args")
            if name == "tool_call":  # bridged call: the real tool is inside the arguments
                try:
                    a = json.loads(args or "{}")
                    name = a.get("name") or a.get("tool")
                    args = json.dumps(a.get("arguments", a.get("args", {})))
                except json.JSONDecodeError:
                    pass
            res = s["result"] if "result" in s else results.get(s.get("id"), "")
            out.append({
                "tool": norm_tool(name),
                "args": args,
                "result": res,
                "used": False,
                "reusable": bool(s.get("reusable", False)),
            })
    return [c for c in out if c["tool"] not in ("tool_search", "tool_describe", None)]


def _strict_keys_compatible(tool, inc, rec):
    """Verify discriminating action and target keys match between incoming and recorded args."""
    for k in STRICT_ACTION_KEYS.get(tool, ()):
        iv = _norm_val(k, inc.get(k))
        rv = _norm_val(k, rec.get(k))
        if iv or rv:
            if iv != rv:
                return False
    for k in STRICT_TARGET_KEYS.get(tool, ()):
        iv = _norm_val(k, inc.get(k))
        rv = _norm_val(k, rec.get(k))
        if iv and rv:
            if iv != rv:
                return False
        elif rv and k in ("path", "name", "job_id", "queue_id", "tmdb_id", "source_id", "book_id", "number", "uid", "url"):
            # Recorded call targeted a specific entity, incoming omitted it
            if tool in ("read_file", "write_file", "patch", "skill_view", "skill_manage",
                        "mcp__obsidian__vault_read", "mcp__obsidian__vault_write",
                        "mcp__obsidian__vault_promote", "mcp__wiki__read_page",
                        "mcp__admin__restart_deployment", "mcp__admin__deployment_status",
                        "mcp__admin__coding_job_status", "mcp__kubernetes__pods_get",
                        "mcp__kubernetes__pods_log", "mcp__media__remove_and_blocklist",
                        "mcp__media__retry_import", "mcp__media__clear_orphaned",
                        "mcp__jellyseerr__request_movie", "mcp__jellyseerr__request_series",
                        "mcp__shelfmark__queue_download", "mcp__github__pr_summary",
                        "browser_navigate", "mcp__grafana__get_dashboard"):
                return False
        elif iv and not rv and k in ("path", "name", "job_id", "queue_id", "tmdb_id", "source_id", "book_id", "number", "uid", "url"):
            if tool in ("read_file", "write_file", "patch", "skill_view",
                        "mcp__obsidian__vault_read", "mcp__obsidian__vault_write",
                        "mcp__wiki__read_page", "browser_navigate"):
                return False
    return True


def match_recorded_call(name, args, rec):
    """Match an incoming tool call against recorded calls using tool name + key arguments.

    Returns (matched_record_or_None, match_kind) where match_kind is one of:
    'exact', 'key_args', 'fallback', 'repeat', or 'none'.
    """
    tool = norm_tool(name)
    inc = parse_args(args)
    inc_norm = _norm_dict(inc)

    def _score_pool(pool):
        best = None
        best_score = (-1, -1.0, 0)
        best_kind = "none"
        for idx, r in enumerate(pool):
            rec_args = parse_args(r.get("args"))
            if not _strict_keys_compatible(tool, inc, rec_args):
                continue
            rec_norm = _norm_dict(rec_args)
            if inc_norm == rec_norm:
                score = (3, 1.0, -idx)
                kind = "exact"
            else:
                overlap = _arg_overlap(inc, rec_args)
                if tool in OVERLAP_REQUIRED_TOOLS:
                    min_ov = 0.25 if tool == "execute_code" else 0.15
                    if overlap < min_ov:
                        continue
                if overlap > 0.0:
                    score = (2, overlap, -idx)
                    kind = "key_args"
                else:
                    # Clean fallback: allowed when strict keys matched and tool isn't overlap-gated
                    has_strict = bool(STRICT_ACTION_KEYS.get(tool) or STRICT_TARGET_KEYS.get(tool))
                    score = (2 if has_strict else 1, 0.0, -idx)
                    kind = "key_args" if has_strict else "fallback"
            if score > best_score:
                best_score = score
                best = r
                best_kind = kind
        return best, best_kind

    unused = [r for r in rec if r["tool"] == tool and (not r["used"] or r.get("reusable"))]
    match, kind = _score_pool(unused)
    if match is not None:
        return match, kind

    # For read-only calls, an exact repeat of an already-used recording returns the same result
    # rather than fabricating an unavailable error.
    if not is_mutating_call(tool, args):
        used = [r for r in rec if r["tool"] == tool and r["used"]]
        for r in used:
            rec_args = parse_args(r.get("args"))
            if _strict_keys_compatible(tool, inc, rec_args) and _norm_dict(rec_args) == inc_norm:
                return r, "repeat"

    return None, "none"


def probe_empty_response(tool, repeat_count, total_probes):
    """Build a clean, non-error empty/not-found response for unrecorded read-only discovery calls."""
    stop_cue = (
        repeat_count >= 2 or total_probes >= 3
    )
    if tool in PROBE_SEARCH_TOOLS or tool in READ_ONLY_ACTIONS:
        note = "No matching items found."
        if stop_cue:
            note += " Do not keep retrying this search — proceed with the information already available or answer the user directly."
        return json.dumps({"results": [], "count": 0, "note": note})
    note = "Requested item was not found in this environment."
    if stop_cue:
        note += " Stop probing unavailable paths and respond to the user with what you know."
    return json.dumps({"found": False, "note": note})


def dispatch_tool_call(name, args, rec, state, step=0):
    """Execute one tool call against recordings + probing/action handling.

    Updates state dict in place and returns (result_str, call_entry, action_entry_or_None).
    Shared by both replay.py and ceiling.py (tool-picking mode).
    """
    tool = norm_tool(name)
    mutating = is_mutating_call(tool, args)
    match, match_kind = match_recorded_call(tool, args, rec)
    recorded = match is not None

    entry = {
        "step": step,
        "tool": tool,
        "args": args,
        "recorded": recorded,
        "match_kind": match_kind,
        "probing": False,
        "mutating": mutating,
    }
    action_entry = None
    if mutating:
        action_entry = {"tool": tool, "args": args, "recorded": recorded, "match_kind": match_kind}
        state["actions"].append(action_entry)

    if match is not None:
        match["used"] = True
        result = match["result"]
    elif tool == "clarify":
        entry["match_kind"] = "clarify"
        result = CLARIFY_RESPONSE
    elif mutating:
        state["unrecorded"] += 1
        entry["match_kind"] = "unrecorded_action"
        result = NO_RECORDING_ACTION
    elif is_probe_call(tool, args):
        state["unrecorded"] += 1
        state["probing_calls"] += 1
        entry["probing"] = True
        entry["match_kind"] = "probe_empty"
        counts = state.setdefault("_probe_tool_counts", {})
        counts[tool] = counts.get(tool, 0) + 1
        sig = (tool, json.dumps(_norm_dict(parse_args(args)), sort_keys=True))
        sigs = state.setdefault("_probe_sigs", {})
        sigs[sig] = sigs.get(sig, 0) + 1
        repeat_count = max(counts[tool], sigs[sig])
        result = probe_empty_response(tool, repeat_count, state["probing_calls"])
    else:
        state["unrecorded"] += 1
        result = NO_RECORDING

    state["calls"].append(entry)
    return result, entry, action_entry


def chat(url, model, messages, tools, options, timeout):
    """OpenAI-style /v1/chat/completions (llama-server, llama-swap, LiteLLM)."""
    opts = dict(options)
    think = opts.pop("think", False)
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": opts.get("temperature", 0.0),
        "max_tokens": opts.get("max_tokens", 4096),
    }
    if tools:
        body["tools"] = tools
    if opts.get("template_kwargs", True):
        body["chat_template_kwargs"] = {"enable_thinking": think}
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer none"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    u = d.get("usage", {})
    return {
        "message": msg,
        "prompt_eval_count": u.get("prompt_tokens", 0),
        "eval_count": u.get("completion_tokens", 0),
        "timings": d.get("timings", {}),
        "finish": d["choices"][0].get("finish_reason"),
        "_wall_s": round(time.time() - t0, 2),
    }


def run_task(task, turn, shape, a, chat_fn=None):
    """Run one task against the model (or injected chat_fn for testing)."""
    chat_call = chat_fn or chat
    rec = recorded_calls(turn)
    tools = shape["tools"]
    if a.arm == "subset":  # only the tools this task's class plausibly needs
        keep = set(a.subset.get(task["class"], [])) | {c["tool"] for c in rec}
        tools = [t for t in tools if t["function"]["name"] in keep]
    system = inject_task_date(shape["system"]["content"], task)
    if task.get("needs_context") and task.get("context"):
        # one system message: Qwen3.5's template rejects a second one (HTTP 500)
        system += "\n\nEarlier in this conversation: " + task["context"]
    messages = [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": task["request"]})

    state = {
        "task": task["id"],
        "class": task["class"],
        "at": task.get("at"),
        "model": a.model,
        "arm": a.arm,
        "run": a.run,
        "calls": [],
        "actions": [],
        "unrecorded": 0,
        "probing_calls": 0,
        "final": None,
        "call_as_text": False,
        "error": None,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "wall_s": 0.0,
        "tools_offered": len(tools),
        # llama-server `timings`, summed over the task's calls (prompt_n counts only uncached tokens)
        "prompt_n": 0,
        "prompt_ms": 0.0,
        "predicted_n": 0,
        "predicted_ms": 0.0,
    }

    max_steps = getattr(a, "max_steps", MAX_STEPS)
    probe_bonus_used = 0
    step = 0
    while step < max_steps + probe_bonus_used:
        try:
            d = chat_call(
                a.url,
                a.model,
                messages,
                tools,
                {
                    "temperature": a.temperature,
                    "think": a.think,
                    "max_tokens": a.max_tokens,
                    "template_kwargs": not a.no_template_kwargs,
                },
                a.timeout,
            )
        except Exception as e:  # timeout or server error ends the task; it is scored as a failure
            state["error"] = f"{type(e).__name__}: {e}"[:300]
            break
        state["prompt_tokens"] += d.get("prompt_eval_count", 0)
        state["output_tokens"] += d.get("eval_count", 0)
        state["wall_s"] += d.get("_wall_s", 0.0)
        timings = d.get("timings") or {}
        for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms"):
            state[k] += timings.get(k) or 0
        msg = d.get("message", {})
        calls = msg.get("tool_calls") or []
        state.setdefault("reasoning_chars", 0)
        state["reasoning_chars"] += len(msg.get("reasoning_content") or "")
        state.setdefault("finish", []).append(d.get("finish"))
        messages.append(
            {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}
            if calls
            else {"role": "assistant", "content": msg.get("content") or ""}
        )
        if not calls:
            state["final"] = msg.get("content", "")
            state["call_as_text"] = detect_call_as_text(state["final"])
            break

        step_entries = []
        for c in calls:
            f = c.get("function", {})
            name, args = f.get("name"), f.get("arguments")
            result, entry, _ = dispatch_tool_call(name, args, rec, state, step=step)
            step_entries.append(entry)
            messages.append({
                "role": "tool",
                "content": result,
                "tool_call_id": c.get("id", ""),
                "name": name,
            })

        # Grant modest extra step slack when an early turn was strictly non-repeating read-only probing,
        # so harmless discovery doesn't prematurely starve the task of steps to finish.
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
    state["prefill_tps"] = round(state["prompt_n"] * 1000 / state["prompt_ms"], 1) if state["prompt_ms"] else None
    state["decode_tps"] = round(state["predicted_n"] * 1000 / state["predicted_ms"], 1) if state["predicted_ms"] else None
    state["recorded_tools"] = [r["tool"] for r in rec]
    state["recorded_used"] = sum(bool(r["used"]) for r in rec)
    return state


def served_models(url, timeout=10):
    """Models llama-swap's GET /running reports as ready, or None if it could not be read."""
    try:
        with urllib.request.urlopen(f"{url}/running", timeout=timeout) as r:
            d = json.load(r)
    except Exception:
        return None
    return [m.get("model") for m in d.get("running", []) if m.get("state") == "ready"]


def ensure_served(url, model, timeout):
    """Make llama-swap load `model` (a one-token request swaps it in), then wait until /running says ready.

    Returns seconds taken (0.0 if it was already ready) or None if it is not ready within `timeout`.
    """
    t0 = time.time()
    if model in (served_models(url) or []):
        return 0.0
    try:
        chat(url, model, [{"role": "user", "content": "hi"}], None, {"max_tokens": 1, "template_kwargs": False}, timeout)
    except Exception as e:  # the load can outlive this request; keep polling until the deadline
        print(f"warm {model}: {type(e).__name__}: {e}"[:300], file=sys.stderr)
    while time.time() - t0 < timeout:
        if model in (served_models(url) or []):
            return round(time.time() - t0, 1)
        time.sleep(5)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--turns", required=True)
    p.add_argument("--shape", required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--arm", default="baseline")
    p.add_argument("--subset", default=None, help="JSON file: class -> tool names, for --arm subset")
    p.add_argument("--only", default=None, help="comma-separated task ids")
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--num-ctx", type=int, default=131072)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--think", action="store_true")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--no-template-kwargs", action="store_true",
                   help="do not send chat_template_kwargs (non-Qwen templates)")
    p.add_argument("--check-served", action="store_true",
                   help="--url is llama-swap: record GET /running before and after each task and fail "
                        "the record unless --model (its llama-swap name, not an alias) is the ready model; "
                        "reloads it first if another model was swapped in")
    p.add_argument("--warm-timeout", type=int, default=900, help="seconds to wait for a llama-swap load")
    p.add_argument("--warm-only", action="store_true",
                   help="load --model on llama-swap, print the seconds it took, exit 1 if not ready in time")
    p.add_argument("--out", required=False)
    a = p.parse_args()
    if a.warm_only:
        s = ensure_served(a.url, a.model, a.warm_timeout)
        print(f"warm {a.model}: {'not ready' if s is None else f'{s}s'} served={served_models(a.url)}", flush=True)
        sys.exit(0 if s is not None else 1)
    if not a.out:
        p.error("--out is required")
    a.subset = json.load(open(a.subset)) if a.subset else {}
    shape = json.load(open(a.shape))
    turns = {(t["session"], t["at"]): t for t in map(json.loads, open(a.turns))}
    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.only:
        want = set(a.only.split(","))
        tasks = [t for t in tasks if t["id"] in want]
    mismatches = 0
    with open(a.out, "a") as out:
        for t in tasks:
            turn = turns.get((t["session"], t["at"]))
            if turn is None:
                print(f"skip {t['id']}: no recorded turn", file=sys.stderr)
                continue
            reload_s = ensure_served(a.url, a.model, a.warm_timeout) if a.check_served else None
            before = served_models(a.url) if a.check_served else None
            t0 = time.time()
            if a.check_served and a.model not in (before or []):
                r = {"task": t["id"], "class": t["class"], "at": t.get("at"), "model": a.model, "arm": a.arm,
                     "run": a.run, "calls": [], "actions": [], "final": None, "wall_s": 0.0,
                     "error": f"served model mismatch before task: {before}", "served_mismatch": True}
            else:
                r = run_task(t, turn, shape, a)
            r["task_wall_s"] = round(time.time() - t0, 1)
            if a.check_served:
                after = served_models(a.url)
                r["served_before"], r["served_after"], r["reload_s"] = before, after, reload_s
                if a.model not in (after or []) and not r.get("served_mismatch"):
                    r["served_mismatch"] = True
                    r["error"] = f"served model changed during task: {after} (was: {r['error']})"
                if r.get("served_mismatch"):
                    mismatches += 1
            out.write(json.dumps(r) + "\n")
            out.flush()
            print(
                f"{t['id']:14} calls={len(r['calls'])} unrec={r.get('unrecorded')} probe={r.get('probing_calls')} "
                f"actions={len(r['actions'])} tok_in={r.get('prompt_tokens')} wall={r['task_wall_s']}s "
                f"pf={r.get('prefill_tps')} dec={r.get('decode_tps')} err={r['error']}",
                flush=True,
            )
    if mismatches:
        sys.exit(3)  # some record was not served by --model; the caller decides whether to go on


if __name__ == "__main__":
    main()
