# -*- coding: utf-8 -*-
"""Tests for the weekly TradingAgents watch pool."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.services import tradingagents_pool as pool

# 2026-11-07 是星期六
_SAT_11 = datetime(2026, 11, 7, 11, 0)


class ParseTest(unittest.TestCase):
    def test_pool_and_schedule(self):
        self.assertEqual(pool.parse_pool(" aapl, MSFT，aapl ,, nvda"), ["AAPL", "MSFT", "NVDA"])
        self.assertEqual(pool.parse_pool(None), [])
        self.assertEqual(pool.parse_schedule("Saturday 10:00"), (5, 10, 0))
        self.assertEqual(pool.parse_schedule(None), (5, 10, 0))
        for bad in ("someday 10:00", "saturday", "saturday 25:00"):
            with self.assertRaises(ValueError):
                pool.parse_schedule(bad)

    def test_latest_slot(self):
        self.assertEqual(pool.latest_slot(_SAT_11, 5, 10, 0), datetime(2026, 11, 7, 10, 0))
        self.assertEqual(pool.latest_slot(datetime(2026, 11, 7, 9, 0), 5, 10, 0), datetime(2026, 10, 31, 10, 0))
        self.assertEqual(pool.latest_slot(datetime(2026, 11, 4, 12, 0), 5, 10, 0), datetime(2026, 10, 31, 10, 0))


class RunPoolOnceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "pool_state.json"
        env = patch.dict(os.environ, {pool.POOL_ENV: "AAA,BBB,CCC", pool.SCHEDULE_ENV: "saturday 10:00"})
        env.start()
        self.addCleanup(env.stop)

    def _run(self, research, now=_SAT_11):
        return pool.run_pool_once(now=now, research=research, path=self.path)

    def _state(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_disabled_without_pool(self):
        with patch.dict(os.environ, {pool.POOL_ENV: ""}):
            self.assertEqual(self._run(lambda c: "completed")["status"], "disabled")

    def test_first_enable_does_not_backfill(self):
        result = self._run(lambda c: self.fail("should not research on first enable"))
        self.assertEqual(result["status"], "initialized")
        self.assertEqual(self._run(lambda c: self.fail("same slot"))["status"], "done")

    def test_schedule_change_does_not_backfill_older_slot(self):
        # 周三 12:00 那轮已跑完，改成周六 10:00 后，上一个周六（更早）不补跑
        self.path.write_text(json.dumps({"completed_slot": "2026-11-04T12:00:00"}), encoding="utf-8")
        result = self._run(lambda c: self.fail("older slot"), now=datetime(2026, 11, 6, 9, 0))
        self.assertEqual(result["status"], "done")

    def test_runs_each_code_once_and_failures_do_not_stop_the_round(self):
        self.path.write_text(json.dumps({"completed_slot": "2026-10-31T10:00:00"}), encoding="utf-8")
        calls = []

        def research(code):
            calls.append(code)
            if code == "BBB":
                raise RuntimeError("boom")
            return "completed"

        result = self._run(research)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(calls, ["AAA", "BBB", "CCC"])
        self.assertEqual(result["results"], {"AAA": "completed", "BBB": "failed", "CCC": "completed"})
        self.assertEqual(self._state()["completed_slot"], "2026-11-07T10:00:00")
        self.assertEqual(self._run(research)["status"], "done")
        self.assertEqual(len(calls), 3)

    def test_timeout_pauses_and_resumes_with_remaining_codes(self):
        self.path.write_text(json.dumps({"completed_slot": "2026-10-31T10:00:00"}), encoding="utf-8")
        outcomes = iter(["completed", "timeout"])
        self.assertEqual(self._run(lambda c: next(outcomes))["status"], "paused")
        resumed = []
        result = self._run(lambda c: resumed.append(c) or "completed")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(resumed, ["BBB", "CCC"])


class ResearchOneTest(unittest.TestCase):
    def test_waits_when_queue_full_then_for_completion(self):
        from src.services.task_queue import TaskStatus
        from src.services.tradingagents_tasks import TradingAgentsQueueError

        submits = iter([TradingAgentsQueueError("tradingagents_queue_full", "full"), SimpleNamespace(task_id="t1")])

        def submit(service, code, **kwargs):
            self.assertEqual(kwargs, {"source": "pool"})
            value = next(submits)
            if isinstance(value, Exception):
                raise value
            return value

        statuses = iter([TaskStatus.PENDING, TaskStatus.PROCESSING, TaskStatus.COMPLETED])
        queue = SimpleNamespace(get_task=lambda task_id: SimpleNamespace(status=next(statuses), error=None))
        sleeps = []
        with (
            patch("src.services.tradingagents_tasks.submit_research", side_effect=submit),
            patch("src.services.tradingagents_tasks.queue_position", return_value=2),
            patch("src.services.task_queue.get_task_queue", return_value=queue),
        ):
            self.assertEqual(pool._research_one(object(), "AAA", sleep=sleeps.append), "completed")
        self.assertEqual(len(sleeps), 3)

    def test_waits_for_the_web_task_when_the_same_research_is_already_queued(self):
        from src.services.task_queue import TaskStatus
        from src.services.tradingagents_tasks import TradingAgentsQueueError

        dup = TradingAgentsQueueError("tradingagents_duplicate", "dup", task_id="web-1")
        seen = []
        queue = SimpleNamespace(get_task=lambda task_id: seen.append(task_id) or SimpleNamespace(
            status=TaskStatus.COMPLETED, error=None))
        with (
            patch("src.services.tradingagents_tasks.submit_research", side_effect=dup),
            patch("src.services.task_queue.get_task_queue", return_value=queue),
        ):
            self.assertEqual(pool._research_one(object(), "AAA", sleep=lambda s: None), "completed")
        self.assertEqual(seen, ["web-1"])


class BackgroundTaskTest(unittest.TestCase):
    def test_registered_only_when_enabled_and_valid(self):
        enabled = SimpleNamespace(tradingagents_enabled=True)
        with patch.dict(os.environ, {pool.POOL_ENV: "AAA", pool.SCHEDULE_ENV: "saturday 10:00"}):
            tasks = pool.build_pool_background_tasks(enabled)
            self.assertEqual([t["name"] for t in tasks], [pool.POOL_TASK_NAME])
            self.assertEqual(pool.build_pool_background_tasks(SimpleNamespace(tradingagents_enabled=False)), [])
        with patch.dict(os.environ, {pool.POOL_ENV: "AAA", pool.SCHEDULE_ENV: "funday 10:00"}):
            self.assertEqual(pool.build_pool_background_tasks(enabled), [])
        with patch.dict(os.environ, {pool.POOL_ENV: ""}):
            self.assertEqual(pool.build_pool_background_tasks(enabled), [])


if __name__ == "__main__":
    unittest.main()
