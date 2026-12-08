# -*- coding: utf-8 -*-
"""Tests for the TradingAgents context-focus patches."""

from __future__ import annotations

import unittest

from src.services import tradingagents_focus as fc

_POINTS = "\n".join(f"- 要点 {i}：毛利率 {40 + i}%（2026Q3，SEC 10-Q）" for i in range(8))


class KeyPointsTest(unittest.TestCase):
    def test_extracts_the_section_until_the_next_heading(self):
        report = f"# 技术面报告\n正文\n## 核心要点\n{_POINTS}\n## 附表\n| a | b |"
        self.assertEqual(fc.extract_key_points(report), _POINTS)
        self.assertEqual(fc.extract_key_points(f"## 核心要点（2026-11-05）\n{_POINTS}"), _POINTS)

    def test_missing_or_short_section_falls_back(self):
        self.assertIsNone(fc.extract_key_points("正文，没有要点"))
        self.assertIsNone(fc.extract_key_points("## 核心要点\n- 太短"))
        self.assertIsNone(fc.extract_key_points(None))
        original = lambda text, source: f"FULL:{text}"  # noqa: E731
        self.assertEqual(fc.digest_report("正文", "market", original), "FULL:正文")
        digest = fc.digest_report(f"正文\n## 核心要点\n{_POINTS}", "market", original)
        self.assertTrue(digest.startswith(_POINTS))
        self.assertIn(fc.DIGEST_NOTE, digest)


class ToolWrapperTest(unittest.TestCase):
    def tearDown(self):
        fc.set_reference_topics([])

    def test_global_news_limit_is_capped(self):
        calls = []
        wrapped = fc._wrap_global_news(lambda *a, **k: calls.append((a, k)) or "ok")
        wrapped("2026-11-05", 7, 40)
        wrapped("2026-11-05", 7, None)
        wrapped("2026-11-05", look_back_days=7, limit=30)
        self.assertEqual(calls[0][0], ("2026-11-05", 7, fc.GLOBAL_NEWS_MAX))
        self.assertEqual(calls[1][0], ("2026-11-05", 7, None))
        self.assertEqual(calls[2][1]["limit"], fc.GLOBAL_NEWS_MAX)

    def test_prediction_markets_skip_topics_already_in_the_reference(self):
        calls = []
        wrapped = fc._wrap_prediction_markets(lambda *a, **k: calls.append(a) or "markets")
        self.assertEqual(wrapped("recession 2026", 6, None), "markets")  # 没有参考块时照常查
        fc.set_reference_topics(["US recession", "AI bubble", "Fed rate hike", "AAPL"])
        for topic in ("recession 2026", "AI bubble burst", "Fed rate hike December 2026", "Apple AAPL"):
            self.assertIn("reference block", wrapped(topic, 6, None))
        self.assertEqual(wrapped("SK hynix", 6, None), "markets")
        self.assertEqual(len(calls), 2)

    def test_stock_data_is_trimmed_to_recent_window(self):
        calls = []
        wrapped = fc._wrap_stock_data(lambda *a, **k: calls.append(a) or "Date,Close\n")
        out = wrapped("GOOGL", "2025-04-01", "2026-10-29")
        self.assertEqual(calls[0], ("GOOGL", "2026-05-02", "2026-10-29"))
        self.assertTrue(out.startswith("# Trimmed to the last 180 calendar days"))
        self.assertEqual(wrapped("GOOGL", "2026-09-01", "2026-10-29"), "Date,Close\n")
        self.assertEqual(calls[1], ("GOOGL", "2026-09-01", "2026-10-29"))

    def test_indicator_rows_drop_non_trading_days_and_round(self):
        raw = ("## rsi values from 2026-10-01 to 2026-10-05:\n\n"
               "2026-10-05: N/A: Not a trading day (weekend or holiday)\n"
               "2026-10-04: N/A: Not a trading day (weekend or holiday)\n"
               "2026-10-03: 61.234567890123\n"
               "2026-10-02: 0.0123456789\n"
               "2026-10-01: N/A: insufficient price history\n\n"
               "RSI: description")
        out = fc.denoise_indicator(raw)
        self.assertNotIn("Not a trading day", out)
        self.assertIn("2026-10-03: 61.23\n", out)
        self.assertIn("2026-10-02: 0.01235\n", out)
        self.assertIn("2026-10-01: N/A: insufficient price history", out)
        self.assertTrue(out.endswith("RSI: description"))
        all_missing = "## rsi\n\n2026-10-05: N/A: Not a trading day (weekend or holiday)\n\nRSI"
        self.assertEqual(fc.denoise_indicator(all_missing), all_missing)


if __name__ == "__main__":
    unittest.main()
