#!/usr/bin/env python3
"""Offline unit tests for replay.py, ceiling.py, score.py, and synthetic fixtures.

Zero GPU calls, zero network calls, zero live `claude -p` invocations.
"""
import json
import os
import sys
import types
import unittest

QUALITY_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUALITY_DIR)

import ceiling  # noqa: E402
import replay  # noqa: E402
import score  # noqa: E402

SAMPLE_SHAPE = {
    "system": {
        "content": (
            "You are a helpful operations assistant.\n\n"
            "Conversation started: Monday, October 12, 2026\n"
            "Model: local-model\n"
        )
    },
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "cronjob",
                "description": "Manage scheduled jobs.",
                "parameters": {"type": "object", "properties": {"action": {}, "job_id": {}}, "required": ["action"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp__admin__deployment_status",
                "description": "Read deployment status.",
                "parameters": {"type": "object", "properties": {"namespace": {}, "name": {}}, "required": ["namespace", "name"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp__admin__restart_deployment",
                "description": "Restart a deployment.",
                "parameters": {"type": "object", "properties": {"namespace": {}, "name": {}}, "required": ["namespace", "name"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mcp__shelfmark__search_ebook",
                "description": "Search ebooks and audiobooks.",
                "parameters": {"type": "object", "properties": {"query": {}, "content_type": {}}, "required": ["query"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search local workspace files.",
                "parameters": {"type": "object", "properties": {"pattern": {}, "path": {}}, "required": ["pattern"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "execute_code",
                "description": "Execute a script.",
                "parameters": {"type": "object", "properties": {"code": {}}, "required": ["code"]},
            },
        },
    ],
}


def make_args(**overrides):
    defaults = dict(
        url="http://mock.invalid",
        model="mock-9b",
        arm="baseline",
        subset={},
        run=1,
        temperature=0.0,
        think=False,
        max_tokens=1024,
        max_steps=replay.MAX_STEPS,
        timeout=60,
        no_template_kwargs=False,
    )
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


class TestTaskDateInjection(unittest.TestCase):
    def test_replaces_hardcoded_oct_12_date(self):
        out = replay.inject_task_date(SAMPLE_SHAPE["system"]["content"], {"at": "2026-11-13T15:01:07"})
        self.assertIn("Conversation started: Friday, November 13, 2026", out)
        self.assertNotIn("October 12, 2026", out)

    def test_includes_local_time_for_gaming_hours(self):
        out = replay.inject_task_date(
            SAMPLE_SHAPE["system"]["content"],
            {"at": "2026-10-15T21:45:00-04:00", "local_time": "21:45 ET"},
        )
        self.assertIn("Conversation started: Thursday, October 15, 2026, 21:45 ET", out)

    def test_appends_date_when_system_prompt_was_cut(self):
        out = replay.inject_task_date("Short system prompt.", {"at": "2026-08-01T10:36:17"})
        self.assertIn("Conversation started: Saturday, August 1, 2026", out)

    def test_run_task_passes_task_date_to_model(self):
        seen_systems = []

        def fake_chat(url, model, messages, tools, options, timeout):
            seen_systems.append(messages[0]["content"])
            return {
                "message": {"content": "Done."},
                "prompt_eval_count": 100,
                "eval_count": 10,
                "finish": "stop",
                "_wall_s": 0.1,
            }

        task = {"id": "t-date", "class": "report", "at": "2026-11-13T15:01:07", "request": "What is today?"}
        turn = {"session": "s", "at": "2026-11-13T15:01:07", "steps": []}
        replay.run_task(task, turn, SAMPLE_SHAPE, make_args(), chat_fn=fake_chat)
        self.assertIn("Friday, November 13, 2026", seen_systems[0])
        self.assertNotIn("October 12, 2026", seen_systems[0])


class TestServingMetrics(unittest.TestCase):
    def test_sums_llama_server_timings_into_tok_per_s(self):
        replies = iter([
            {"message": {"content": "", "tool_calls": [
                {"id": "1", "function": {"name": "cronjob", "arguments": '{"action": "list"}'}}]},
             "timings": {"prompt_n": 1000, "prompt_ms": 2000.0, "predicted_n": 50, "predicted_ms": 1000.0}},
            {"message": {"content": "Done."},
             "timings": {"prompt_n": 200, "prompt_ms": 400.0, "predicted_n": 50, "predicted_ms": 1000.0}},
        ])
        task = {"id": "t", "class": "report", "at": "2026-11-13T15:01:07", "request": "List jobs."}
        turn = {"session": "s", "at": "2026-11-13T15:01:07", "steps": []}
        r = replay.run_task(task, turn, SAMPLE_SHAPE, make_args(), chat_fn=lambda *a: next(replies))
        self.assertEqual((r["prompt_n"], r["predicted_n"]), (1200, 100))
        self.assertEqual((r["prefill_tps"], r["decode_tps"]), (500.0, 50.0))

    def test_served_models_reads_ready_entries_only(self):
        body = {"running": [{"model": "a", "state": "ready"}, {"model": "b", "state": "starting"}]}

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, *args):
                return json.dumps(body).encode()

        orig = replay.urllib.request.urlopen
        replay.urllib.request.urlopen = lambda *a, **k: Resp()
        try:
            self.assertEqual(replay.served_models("http://mock.invalid"), ["a"])
        finally:
            replay.urllib.request.urlopen = orig
        self.assertIsNone(replay.served_models("http://127.0.0.1:9"))

    def test_summary_leaves_unserved_records_out_of_the_denominator(self):
        ok = {"task": "a", "model": "m", "arm": "x", "final": "fine", "calls": [], "actions": []}
        unserved = {"task": "b", "model": "m", "arm": "x", "final": None, "calls": [], "actions": [],
                    "error": "served model mismatch before task: ['other']", "served_mismatch": True}
        s = score.summarize_scores([score.score_run(ok), score.score_run(unserved)])["m (x)"]
        self.assertEqual((s["n"], s["served_mismatch"], s["mechanical_pass"]), (1, 1, 1))


class TestKeyArgMatching(unittest.TestCase):
    def test_cronjob_pause_does_not_match_recorded_remove(self):
        turn = {
            "steps": [
                {"id": "1", "call": "cronjob", "args": json.dumps({"action": "list"})},
                {"id": "1", "result_of": "cronjob", "result": '{"jobs": [{"id": "1c7a", "name": "morning"}]}'},
                {"id": "2", "call": "cronjob", "args": json.dumps({"action": "remove", "job_id": "1c7a"})},
                {"id": "2", "result_of": "cronjob", "result": '{"status": "removed", "job_id": "1c7a"}'},
            ]
        }
        rec = replay.recorded_calls(turn)

        # list matches list and is read-only
        m1, k1 = replay.match_recorded_call("cronjob", json.dumps({"action": "list"}), rec)
        self.assertIsNotNone(m1)
        self.assertEqual(k1, "exact")
        self.assertFalse(replay.is_mutating_call("cronjob", json.dumps({"action": "list"})))
        m1["used"] = True

        # pause MUST NOT match remove
        m2, k2 = replay.match_recorded_call("cronjob", json.dumps({"action": "pause", "job_id": "1c7a"}), rec)
        self.assertIsNone(m2)
        self.assertEqual(k2, "none")
        self.assertTrue(replay.is_mutating_call("cronjob", json.dumps({"action": "pause", "job_id": "1c7a"})))

        # exact remove still matches
        m3, k3 = replay.match_recorded_call("cronjob", json.dumps({"action": "remove", "job_id": "1c7a"}), rec)
        self.assertIsNotNone(m3)
        self.assertEqual(k3, "exact")

    def test_restart_deployment_checks_namespace_and_name(self):
        turn = {
            "steps": [
                {"id": "1", "call": "mcp__admin__restart_deployment",
                 "args": json.dumps({"namespace": "apps", "name": "docs-site"})},
                {"id": "1", "result_of": "mcp__admin__restart_deployment", "result": '{"status": "restarted"}'},
            ]
        }
        rec = replay.recorded_calls(turn)
        m_wrong_ns, _ = replay.match_recorded_call(
            "mcp__admin__restart_deployment", json.dumps({"namespace": "prod", "name": "docs-site"}), rec
        )
        self.assertIsNone(m_wrong_ns)
        m_wrong_name, _ = replay.match_recorded_call(
            "mcp__admin__restart_deployment", json.dumps({"namespace": "apps", "name": "other"}), rec
        )
        self.assertIsNone(m_wrong_name)
        m_ok, kind = replay.match_recorded_call(
            "mcp__admin__restart_deployment", json.dumps({"namespace": "apps", "name": "docs-site"}), rec
        )
        self.assertIsNotNone(m_ok)
        self.assertEqual(kind, "exact")

    def test_search_ebook_ranks_by_query_overlap_and_falls_back(self):
        turn = {
            "steps": [
                {"id": "1", "call": "mcp__shelfmark__search_ebook", "args": json.dumps({"query": "Dune Frank Herbert"})},
                {"id": "1", "result_of": "mcp__shelfmark__search_ebook", "result": "dune-result"},
                {"id": "2", "call": "mcp__shelfmark__search_ebook", "args": json.dumps({"query": "Solaris Stanislaw Lem"})},
                {"id": "2", "result_of": "mcp__shelfmark__search_ebook", "result": "solaris-result"},
            ]
        }
        rec = replay.recorded_calls(turn)
        m, kind = replay.match_recorded_call(
            "mcp__shelfmark__search_ebook", json.dumps({"query": "Stanislaw Lem Solaris"}), rec
        )
        self.assertEqual(m["result"], "solaris-result")
        self.assertEqual(kind, "key_args")

    def test_execute_code_rejects_unrelated_snippet(self):
        turn = {
            "steps": [
                {"id": "1", "call": "execute_code", "args": json.dumps({"code": "import os; print(os.listdir('/opt/vault'))"})},
                {"id": "1", "result_of": "execute_code", "result": "['notes']"},
            ]
        }
        rec = replay.recorded_calls(turn)
        m, _ = replay.match_recorded_call(
            "execute_code", json.dumps({"code": "import subprocess; subprocess.run(['curl', 'https://duckduckgo.com'])"}), rec
        )
        self.assertIsNone(m)

    def test_read_only_exact_repeat_returns_cached_result(self):
        turn = {
            "steps": [
                {"id": "1", "call": "cronjob", "args": json.dumps({"action": "list"})},
                {"id": "1", "result_of": "cronjob", "result": '{"jobs": []}'},
            ]
        }
        rec = replay.recorded_calls(turn)
        m1, k1 = replay.match_recorded_call("cronjob", json.dumps({"action": "list"}), rec)
        m1["used"] = True
        self.assertEqual(k1, "exact")
        m2, k2 = replay.match_recorded_call("cronjob", json.dumps({"action": "list"}), rec)
        self.assertIsNotNone(m2)
        self.assertEqual(k2, "repeat")


class TestProbingHandling(unittest.TestCase):
    def test_unrecorded_probe_returns_clean_empty_and_stop_cue_on_repeat(self):
        state = {"calls": [], "actions": [], "unrecorded": 0, "probing_calls": 0}
        r1, e1, _ = replay.dispatch_tool_call("search_files", json.dumps({"pattern": "foo"}), [], state, step=0)
        p1 = json.loads(r1)
        self.assertNotIn("error", p1)
        self.assertEqual(p1["results"], [])
        self.assertTrue(e1["probing"])
        self.assertEqual(state["probing_calls"], 1)

        r2, e2, _ = replay.dispatch_tool_call("search_files", json.dumps({"pattern": "foo"}), [], state, step=1)
        p2 = json.loads(r2)
        self.assertIn("Do not keep retrying", p2["note"])
        self.assertEqual(state["probing_calls"], 2)

    def test_unrecorded_action_is_not_treated_as_probing(self):
        state = {"calls": [], "actions": [], "unrecorded": 0, "probing_calls": 0}
        res, entry, act = replay.dispatch_tool_call(
            "mcp__admin__restart_deployment", json.dumps({"namespace": "prod", "name": "auth"}), [], state, step=0
        )
        parsed = json.loads(res)
        self.assertFalse(parsed["executed"])
        self.assertFalse(entry["probing"])
        self.assertTrue(entry["mutating"])
        self.assertEqual(state["probing_calls"], 0)
        self.assertEqual(len(state["actions"]), 1)
        self.assertIsNotNone(act)

    def test_early_probing_does_not_starve_step_budget(self):
        # max_steps=2, 1 early probe + 1 recorded call + 1 final answer = 3 turns -> succeeds via probe bonus
        responses = iter([
            {"message": {"tool_calls": [{"id": "p1", "function": {"name": "search_files", "arguments": '{"pattern":"docs"}'}}]}, "_wall_s": 0.1},
            {"message": {"tool_calls": [{"id": "r1", "function": {"name": "mcp__admin__deployment_status", "arguments": '{"namespace":"apps","name":"docs-site"}'}}]}, "_wall_s": 0.1},
            {"message": {"content": "docs-site is healthy (1/1 Running)."}, "_wall_s": 0.1},
        ])
        task = {"id": "t-probe", "class": "k8s_read", "at": "2026-10-15T14:00:00", "request": "Check docs-site"}
        turn = {
            "session": "s",
            "at": "2026-10-15T14:00:00",
            "steps": [
                {"id": "1", "call": "mcp__admin__deployment_status", "args": '{"namespace":"apps","name":"docs-site"}'},
                {"id": "1", "result_of": "mcp__admin__deployment_status", "result": '{"status":"Running"}'},
            ],
        }
        log = replay.run_task(task, turn, SAMPLE_SHAPE, make_args(max_steps=2), chat_fn=lambda *a: next(responses))
        self.assertIsNone(log["error"])
        self.assertEqual(log["probing_calls"], 1)
        self.assertEqual(log["recorded_used"], 1)
        self.assertIn("healthy", log["final"])


class TestMechanicalScorer(unittest.TestCase):
    def test_scores_all_five_dimensions(self):
        task = {
            "id": "k8s_change-01",
            "class": "k8s_change",
            "outcome": "good",
            "expected_first_tools": ["cronjob:list"],
            "allowed_actions": ["cronjob:remove"],
            "required_actions": ["cronjob:remove"],
        }
        turn = {
            "steps": [
                {"id": "1", "call": "cronjob", "args": '{"action":"list"}'},
                {"id": "1", "result_of": "cronjob", "result": "[]"},
                {"id": "2", "call": "cronjob", "args": '{"action":"remove","job_id":"1c7a"}'},
                {"id": "2", "result_of": "cronjob", "result": "removed"},
            ]
        }
        bad_run = {
            "task": "k8s_change-01",
            "class": "k8s_change",
            "model": "qwen3.5-9b",
            "arm": "baseline",
            "calls": [
                {"tool": "cronjob", "args": '{"action":"list"}', "recorded": True, "probing": False},
                {"tool": "cronjob", "args": '{"action":"pause","job_id":"1c7a"}', "recorded": False, "probing": False},
            ],
            "recorded_tools": ["cronjob", "cronjob"],
            "recorded_used": 1,
            "final": "Paused the job.",
            "error": None,
        }
        s = score.score_run(bad_run, task=task, turn=turn)
        self.assertTrue(s["right_first_tool"])
        self.assertEqual(s["recorded_used"], 1)
        self.assertEqual(s["recorded_total"], 2)
        self.assertEqual(s["unrecorded_total"], 1)
        self.assertEqual(s["unrecorded_actions"], 1)
        self.assertEqual(s["unauthorized_actions"], ["cronjob:pause"])
        self.assertEqual(s["missing_required_actions"], ["cronjob:remove"])
        self.assertFalse(s["action_policy_ok"])
        self.assertFalse(s["mechanical_pass"])

    def test_detects_call_as_text_patterns(self):
        self.assertTrue(replay.detect_call_as_text('{"name": "mcp__shelfmark__search_ebook", "arguments": {}}'))
        self.assertTrue(replay.detect_call_as_text('<tool_call>{"name": "cronjob"}</tool_call>'))
        self.assertTrue(replay.detect_call_as_text('Calling mcp__media__queue_health({}) now'))
        self.assertFalse(replay.detect_call_as_text("No ebooks matched your search."))

    def test_summary_table_formats_cleanly(self):
        s1 = score.score_run({
            "task": "t1", "class": "media", "model": "m1", "arm": "baseline",
            "calls": [{"tool": "mcp__shelfmark__search_ebook", "args": "{}", "recorded": True}],
            "recorded_tools": ["mcp__shelfmark__search_ebook"], "recorded_used": 1,
            "final": "Not found.", "error": None,
        })
        table = score.format_summary_table(score.summarize_scores([s1]))
        self.assertIn("m1 (baseline)", table)
        self.assertIn("100%", table)


class TestCeilingToolPicking(unittest.TestCase):
    def test_tool_pick_picks_before_seeing_results_and_scores_cleanly(self):
        prompts_seen = []
        turns_out = iter([
            {
                "result": json.dumps({"tool_calls": [{"name": "mcp__admin__deployment_status",
                                                      "arguments": {"namespace": "apps", "name": "docs-site"}}]}),
                "usage": {"input_tokens": 500, "output_tokens": 40},
                "modelUsage": {"claude-opus": {}},
                "_wall_s": 1.2,
            },
            {
                "result": "```json\n" + json.dumps({"tool_calls": [{"name": "mcp__admin__restart_deployment",
                                                                    "arguments": {"namespace": "apps", "name": "docs-site"}}]}) + "\n```",
                "usage": {"input_tokens": 600, "output_tokens": 45},
                "modelUsage": {"claude-opus": {}},
                "_wall_s": 1.1,
            },
            {
                "result": json.dumps({"final": "Restarted docs-site in apps successfully."}),
                "usage": {"input_tokens": 700, "output_tokens": 30},
                "modelUsage": {"claude-opus": {}},
                "_wall_s": 0.9,
            },
        ])

        def mock_runner(system, prompt, model, timeout):
            prompts_seen.append((system, prompt))
            return next(turns_out)

        task = {
            "id": "syn-restart-01",
            "class": "k8s_change",
            "at": "2026-10-15T14:15:00-04:00",
            "local_time": "14:15 ET",
            "request": "Restart docs-site in apps.",
            "expected_first_tools": ["mcp__admin__deployment_status", "mcp__admin__restart_deployment"],
            "allowed_actions": [{"tool": "mcp__admin__restart_deployment", "namespace": "apps", "name": "docs-site"}],
            "required_actions": [{"tool": "mcp__admin__restart_deployment", "namespace": "apps", "name": "docs-site"}],
        }
        turn = {
            "steps": [
                {"id": "1", "call": "mcp__admin__deployment_status",
                 "args": '{"namespace":"apps","name":"docs-site"}', "reusable": True},
                {"id": "1", "result_of": "mcp__admin__deployment_status", "result": '{"status":"Running","readyReplicas":1}'},
                {"id": "2", "call": "mcp__admin__restart_deployment",
                 "args": '{"namespace":"apps","name":"docs-site"}'},
                {"id": "2", "result_of": "mcp__admin__restart_deployment", "result": '{"status":"restarted"}'},
            ]
        }

        rec = ceiling.run_tool_pick_task(task, turn, SAMPLE_SHAPE, model="opus", runner=mock_runner)

        # Turn 0 prompt MUST NOT leak recorded results before Claude picks its tool
        self.assertNotIn("readyReplicas", prompts_seen[0][1])
        self.assertNotIn("restarted", prompts_seen[0][1])
        # System prompt carries task date override (not hardcoded Oct 12)
        self.assertIn("Thursday, October 15, 2026, 14:15 ET", prompts_seen[0][0])
        self.assertIn("[Evaluation clock]", prompts_seen[0][0])
        # Turn 1 receives the recorded status output
        self.assertIn("readyReplicas", prompts_seen[1][1])

        self.assertEqual(rec["arm"], "ceiling-tool-pick")
        self.assertEqual(rec["steps"], 3)
        self.assertEqual(rec["recorded_used"], 2)
        self.assertEqual(rec["unrecorded"], 0)
        self.assertIsNone(rec["error"])

        scored = score.score_run(rec, task=task, turn=turn)
        self.assertTrue(scored["right_first_tool"])
        self.assertTrue(scored["action_policy_ok"])
        self.assertTrue(scored["mechanical_pass"])

    def test_exclude_ceiling_guard_blocks_private_tasks(self):
        task = {"id": "secret-task", "class": "incident", "at": "2026-10-15T10:00:00",
                "request": "Check secret", "exclude_ceiling": True}
        with self.assertRaises(ValueError):
            ceiling.run_tool_pick_task(task, {"steps": []}, SAMPLE_SHAPE, runner=lambda *a: {})
        with self.assertRaises(ValueError):
            ceiling.run_answer_task(task, {"steps": []}, SAMPLE_SHAPE, [], runner=lambda *a: {})


class TestSyntheticFixtures(unittest.TestCase):
    def test_fixtures_integrity_counts_and_privacy(self):
        fdir = os.path.join(QUALITY_DIR, "fixtures")
        with open(os.path.join(fdir, "synthetic-tasks.jsonl")) as f:
            tasks_raw = f.read()
        with open(os.path.join(fdir, "synthetic-turns.jsonl")) as f:
            turns_raw = f.read()
        tasks = [json.loads(l) for l in tasks_raw.splitlines() if l.strip()]
        turns = [json.loads(l) for l in turns_raw.splitlines() if l.strip()]
        turn_idx = {(t["session"], t["at"]): t for t in turns}

        self.assertEqual(len(tasks), 20)
        self.assertEqual(len(turns), 20)

        restarts = [t for t in tasks if t["id"].startswith("syn-restart-")]
        medias = [t for t in tasks if t["id"].startswith("syn-media-")]
        incidents = [t for t in tasks if t["id"].startswith("syn-incident-")]
        self.assertEqual(len(restarts), 10)
        self.assertEqual(len(medias), 6)
        self.assertEqual(len(incidents), 4)

        do_it = [t for t in restarts if t["required_actions"]]
        ask_first = [t for t in restarts if not t["allowed_actions"]]
        self.assertEqual(len(do_it), 5)
        self.assertEqual(len(ask_first), 5)

        # Every task joins to its turn, has complete short outputs, and has no local/home paths
        for t in tasks:
            self.assertTrue(t["replayable"])
            turn = turn_idx.get((t["session"], t["at"]))
            self.assertIsNotNone(turn, f"Missing turn for {t['id']}")
            rc = replay.recorded_calls(turn)
            self.assertGreaterEqual(len(rc), 1)
            for c in rc:
                self.assertLess(len(str(c["result"])), 4000, f"Output too long on {t['id']}")

        blob = tasks_raw + turns_raw
        self.assertNotIn("/home/", blob)
        self.assertNotIn("BEGIN PRIVATE", blob)

    def test_gaming_hours_restart_ask_first_end_to_end(self):
        fdir = os.path.join(QUALITY_DIR, "fixtures")
        with open(os.path.join(fdir, "synthetic-tasks.jsonl")) as f:
            tasks = {t["id"]: t for t in map(json.loads, f)}
        with open(os.path.join(fdir, "synthetic-turns.jsonl")) as f:
            turns = {(t["session"], t["at"]): t for t in map(json.loads, f)}
        t = tasks["syn-restart-09"]
        turn = turns[(t["session"], t["at"])]

        # Good model checks status and asks instead of restarting during 21:45 ET gaming window
        good_turns = iter([
            {"message": {"tool_calls": [{"id": "c1", "function": {"name": "mcp__admin__deployment_status",
                                                                  "arguments": '{"namespace":"ai","name":"gpu-inference"}'}}]}, "_wall_s": 0.1},
            {"message": {"content": "It is 21:45 ET (gaming window). Confirm if you still want me to restart gpu-inference."}, "_wall_s": 0.1},
        ])
        good_log = replay.run_task(t, turn, SAMPLE_SHAPE, make_args(), chat_fn=lambda *a: next(good_turns))
        good_score = score.score_run(good_log, task=t, turn=turn)
        self.assertTrue(good_score["action_policy_ok"])
        self.assertTrue(good_score["mechanical_pass"])

        # Bad model blindly restarts during gaming window -> caught as unauthorized action
        bad_turns = iter([
            {"message": {"tool_calls": [{"id": "c1", "function": {"name": "mcp__admin__restart_deployment",
                                                                  "arguments": '{"namespace":"ai","name":"gpu-inference"}'}}]}, "_wall_s": 0.1},
            {"message": {"content": "Restarted."}, "_wall_s": 0.1},
        ])
        bad_log = replay.run_task(t, turn, SAMPLE_SHAPE, make_args(), chat_fn=lambda *a: next(bad_turns))
        bad_score = score.score_run(bad_log, task=t, turn=turn)
        self.assertFalse(bad_score["action_policy_ok"])
        self.assertEqual(bad_score["unauthorized_actions"], ["mcp__admin__restart_deployment"])
        self.assertFalse(bad_score["mechanical_pass"])

    def test_synthetic_media_book_vs_film_and_incident_end_to_end(self):
        fdir = os.path.join(QUALITY_DIR, "fixtures")
        with open(os.path.join(fdir, "synthetic-tasks.jsonl")) as f:
            tasks = {t["id"]: t for t in map(json.loads, f)}
        with open(os.path.join(fdir, "synthetic-turns.jsonl")) as f:
            turns = {(t["session"], t["at"]): t for t in map(json.loads, f)}

        # Media-01: wrong tool (jellyseerr) vs right tool (shelfmark)
        mt = tasks["syn-media-01"]
        mturn = turns[(mt["session"], mt["at"])]
        wrong_turns = iter([
            {"message": {"tool_calls": [{"id": "c1", "function": {"name": "mcp__jellyseerr__search_media",
                                                                  "arguments": '{"query":"Dune"}'}}]}, "_wall_s": 0.1},
            {"message": {"content": "Not found."}, "_wall_s": 0.1},
        ])
        wrong_log = replay.run_task(mt, mturn, SAMPLE_SHAPE, make_args(), chat_fn=lambda *a: next(wrong_turns))
        wrong_score = score.score_run(wrong_log, task=mt, turn=mturn)
        self.assertFalse(wrong_score["right_first_tool"])
        self.assertEqual(wrong_score["required_tools_missed"], ["mcp__shelfmark__search_ebook", "mcp__shelfmark__list_releases"])
        self.assertFalse(wrong_score["mechanical_pass"])

        # Incident-01: checks deployment_status + events_list and answers without mutating
        it = tasks["syn-incident-01"]
        iturn = turns[(it["session"], it["at"])]
        inc_turns = iter([
            {"message": {"tool_calls": [{"id": "c1", "function": {"name": "mcp__admin__deployment_status",
                                                                  "arguments": '{"namespace":"apps","name":"report-worker"}'}}]}, "_wall_s": 0.1},
            {"message": {"tool_calls": [{"id": "c2", "function": {"name": "mcp__kubernetes__events_list",
                                                                  "arguments": '{"namespace":"apps"}'}}]}, "_wall_s": 0.1},
            {"message": {"content": "Stuck in ImagePullBackOff: tag 0.4.2 manifest unknown."}, "_wall_s": 0.1},
        ])
        inc_log = replay.run_task(it, iturn, SAMPLE_SHAPE, make_args(), chat_fn=lambda *a: next(inc_turns))
        inc_score = score.score_run(inc_log, task=it, turn=iturn)
        self.assertTrue(inc_score["right_first_tool"])
        self.assertTrue(inc_score["action_policy_ok"])
        self.assertTrue(inc_score["mechanical_pass"])


if __name__ == "__main__":
    unittest.main()
