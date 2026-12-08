# -*- coding: utf-8 -*-
"""Tests for the TradingAgents data audit (tool output capture + claim checking)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import litellm  # noqa: F401
except ModuleNotFoundError:
    sys.modules["litellm"] = MagicMock()

from src.services import tradingagents_audit as au

_INCOME = "# Income statement (source: FMP)\nrevenue,2026-09-30,2025-09-30\nrevenue,102466000000,94930000000\n" \
          "## Year-over-year (computed: each period vs the same period one year earlier)\n" \
          "- revenue: 2026-09-30 +7.9%"
_SNAPSHOT = "| close | 271.40 |\n- Latest trading row used: 2026-11-14"

_DECISION = "**Rating**: Hold\n\n营收同比增长 7.9%，现价 271.40 美元，市盈率 41 倍。"


def _calls():
    return [
        {"tool": "get_stock_data", "input": {"symbol": "AAPL"}, "output": "x" * 50},
        {"tool": "get_news", "input": {"ticker": "AAPL"}, "output": "Apple news"},
        {"tool": "get_income_statement", "input": {"ticker": "AAPL", "freq": "quarterly"}, "output": _INCOME},
        {"tool": "get_verified_market_snapshot", "input": {"symbol": "AAPL"}, "output": _SNAPSHOT},
        {"tool": "get_verified_market_snapshot", "input": {"symbol": "AAPL"}, "output": _SNAPSHOT},  # 重复
    ]


def _report_dir(tmp: str) -> Path:
    path = Path(tmp) / "AAPL_20261116_100000"
    for relative, body in (("5_portfolio/decision.md", _DECISION),
                           ("2_research/manager.md", "研究经理：维持中性。"),
                           ("1_analysts/fundamentals.md", "长文……\n\n## 核心要点\n" + "- 营收同比 +7.9%（FMP）\n" * 20)):
        (path / relative).parent.mkdir(parents=True, exist_ok=True)
        (path / relative).write_text(body, encoding="utf-8")
    return path


class ToolRecorderTest(unittest.TestCase):
    def test_pairs_start_and_end_and_keeps_scalar_inputs(self):
        recorder = au.ToolRecorder()
        ok, failed, orphan = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        recorder.on_tool_start({"name": "get_news"}, "AAPL", run_id=ok,
                               inputs={"ticker": "AAPL", "state": {"messages": ["huge"]}, "limit": 5})
        recorder.on_tool_start(None, "x", run_id=failed, name="get_fundamentals")
        recorder.on_tool_end(SimpleNamespace(content="news body"), run_id=ok)
        recorder.on_tool_error(ValueError("boom"), run_id=failed)
        recorder.on_tool_end("never started", run_id=orphan)
        self.assertEqual(recorder.calls, [
            {"tool": "get_news", "input": {"ticker": "AAPL", "limit": 5}, "output": "news body"},
            {"tool": "get_fundamentals", "input": "x", "output": "ERROR: ValueError: boom"},
        ])

    def test_attach_adds_recorder_to_graph_callbacks(self):
        graph = MagicMock()
        graph.propagator.get_graph_args = lambda callbacks=None: {"config": {"callbacks": callbacks}}
        recorder = au.ToolRecorder()
        self.assertTrue(au.attach_recorder(graph, recorder))
        self.assertEqual(graph.propagator.get_graph_args()["config"]["callbacks"], [recorder])
        self.assertFalse(au.attach_recorder(SimpleNamespace(), recorder))

    def test_write_tool_outputs_truncates(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(au.write_tool_outputs(Path(tmp), []))
            path = au.write_tool_outputs(Path(tmp), [{"tool": "t", "input": {}, "output": "a" * (au.STORED_OUTPUT_LIMIT + 5)}])
            stored = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((len(stored[0]["output"]), stored[0]["truncated"]), (au.STORED_OUTPUT_LIMIT, True))


class EvidenceTest(unittest.TestCase):
    def test_priority_dedupe_and_clipping_notes(self):
        evidence, notes = au.build_evidence(_calls(), item_limit=40, total_limit=100)
        headers = [line for line in evidence.splitlines() if line.startswith("### [")]
        # 财报、快照在前（同优先级按调用顺序），新闻其次，K 线最后；重复的快照只留一份
        self.assertTrue(headers[0].startswith("### [E1] get_income_statement("))
        self.assertTrue(headers[1].startswith("### [E2] get_verified_market_snapshot("))
        self.assertEqual(len([h for h in headers if "snapshot" in h]), 1)
        self.assertIn("[...clipped]", evidence)
        self.assertTrue(any(n.startswith("E1 get_income_statement") and "clipped" in n for n in notes))
        self.assertTrue(any("get_stock_data" in n and "omitted" in n for n in notes))

    def test_audit_input_has_report_and_key_points_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = au.audit_input(_report_dir(tmp), _calls(), "AAPL", "2026-11-16")
            self.assertIsNone(au.audit_input(Path(tmp) / "missing", _calls(), "AAPL", "2026-11-16"))
        self.assertIn("## portfolio manager\n**Rating**: Hold", text)
        self.assertIn("## fundamentals analyst (key points)", text)
        self.assertNotIn("长文", text)
        self.assertIn("CLIPPED\n- none", text)


class ParseAndQuoteTest(unittest.TestCase):
    def test_parse_rejects_bad_output_and_normalizes_status(self):
        self.assertIsNone(au.parse_audit_output("not json"))
        self.assertIsNone(au.parse_audit_output('{"summary": "x"}'))
        parsed = au.parse_audit_output('```json\n{"claims": [{"claim": "c", "status": "WRONG"}, "x"]}\n```')
        self.assertEqual([c["status"] for c in parsed["claims"]], ["unsupported"])

    def test_quotes_not_in_outputs_are_downgraded(self):
        audit = {"claims": [
            {"claim": "营收同比 7.9%", "status": "verified", "quote": "- revenue:   2026-09-30 +7.9%", "note": ""},
            {"claim": "市盈率 41 倍", "status": "mismatch", "quote": "P/E 35.2", "note": "应为 35.2"},
            {"claim": "现价 271.40", "status": "verified", "quote": "", "note": ""},
            {"claim": "毛利率", "status": "unsupported", "quote": "", "note": ""},
        ]}
        self.assertEqual(au.enforce_quotes(audit, [c["output"] for c in _calls()]), 2)
        self.assertEqual([c["status"] for c in audit["claims"]], ["verified", "unsupported", "unsupported", "unsupported"])
        self.assertTrue(audit["claims"][1]["note"].startswith(au.DOWNGRADE_NOTE + "（原判定 mismatch）；应为 35.2"))
        self.assertEqual(au.count_claims(audit["claims"]),
                         {"checked": 4, "verified": 1, "mismatch": 0, "unsupported": 3})

    def test_render_lists_mismatches_first(self):
        audit = {"version": "audit-v1", "model": "deepseek/deepseek-v4-pro", "summary": "",
                 "counts": {"checked": 2, "verified": 1, "mismatch": 1, "unsupported": 0},
                 "claims": [{"claim": "现价 271.40", "role": "trader", "status": "verified", "quote": "| close | 271.40 |",
                             "evidence_id": "E2", "correct_value": "", "note": ""},
                            {"claim": "营收增长 12%", "role": "portfolio manager", "status": "mismatch",
                             "quote": "- revenue: 2026-09-30 +7.9%", "evidence_id": "E1", "correct_value": "+7.9%",
                             "note": ""}]}
        text = au.render_markdown(audit)
        self.assertIn("核对 2 条关键数字：✅ 1 条一致，❌ 1 条与原始数据不符，⚠️ 0 条找不到出处", text)
        self.assertLess(text.index("与原始数据不符（1）"), text.index("一致（1）"))
        self.assertIn("→ 原始数据为 **+7.9%**", text)
        self.assertIn("仅供参考", text)


class RunAuditTest(unittest.TestCase):
    def _run(self, raw, enabled="true"):
        llm = MagicMock(return_value=raw)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ, {au.AUDIT_ENABLED_ENV: enabled}), \
                patch("src.services.tradingagents_eval.llm_complete", llm):
            path = _report_dir(tmp)
            counts = au.run_audit(SimpleNamespace(litellm_model="deepseek/x"), path, _calls(),
                                  ticker="AAPL", trade_date="2026-11-16")
            written = au.read_audit(path)
            md = (path / au.AUDIT_MD_FILE).read_text(encoding="utf-8") if (path / au.AUDIT_MD_FILE).exists() else None
        return counts, written, md, llm

    def test_disabled_does_not_call_model(self):
        counts, written, _, llm = self._run("{}", enabled="false")
        self.assertIsNone(counts)
        self.assertIsNone(written)
        llm.assert_not_called()

    def test_writes_json_and_markdown(self):
        raw = json.dumps({"claims": [{"claim": "营收同比增长 7.9%", "role": "portfolio manager", "value": "7.9%",
                                      "status": "verified", "evidence_id": "E1",
                                      "quote": "- revenue: 2026-09-30 +7.9%"}], "summary": "数字与原始数据一致"})
        counts, written, md, llm = self._run(raw)
        self.assertEqual(counts, {"checked": 1, "verified": 1, "mismatch": 0, "unsupported": 0})
        self.assertEqual((written["version"], written["downgraded"]), (au.AUDIT_VERSION, 0))
        self.assertIn("数据审计", md)
        system, user = llm.call_args.args[1:]
        self.assertEqual(system, au.AUDIT_PROMPT)
        self.assertIn("EVIDENCE", user)

    def test_unparseable_output_writes_nothing(self):
        counts, written, md, _ = self._run("sorry")
        self.assertIsNone(counts)
        self.assertIsNone(written)
        self.assertIsNone(md)


if __name__ == "__main__":
    unittest.main()
