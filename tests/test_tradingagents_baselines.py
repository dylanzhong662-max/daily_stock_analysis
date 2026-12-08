# -*- coding: utf-8 -*-
"""Tests for the momentum / analyst-consensus baselines of the TradingAgents scorecard."""

from __future__ import annotations

import unittest

from src.services import tradingagents_baselines as bl


def _grades(day, strong_buy=0, buy=0, hold=0, sell=0, strong_sell=0):
    return {"date": day, "analystRatingsStrongBuy": strong_buy, "analystRatingsBuy": buy,
            "analystRatingsHold": hold, "analystRatingsSell": sell, "analystRatingsStrongSell": strong_sell}


class MomentumTest(unittest.TestCase):
    def test_needs_a_full_year(self):
        self.assertIsNone(bl.momentum_signal([100.0] * bl.MOMENTUM_LOOKBACK))

    def test_skips_the_latest_month(self):
        closes = [100.0] + [110.0] * (bl.MOMENTUM_LOOKBACK - bl.MOMENTUM_SKIP) + [50.0] * bl.MOMENTUM_SKIP
        signal = bl.momentum_signal(closes)
        # close[t-252]=100，close[t-21]=110；最近一个月的暴跌不计入
        self.assertEqual(signal, {"value": 0.1, "direction": "bullish"})
        falling = [100.0] + [90.0] * bl.MOMENTUM_LOOKBACK
        self.assertEqual(bl.momentum_signal(falling)["direction"], "bearish")


class ConsensusTest(unittest.TestCase):
    def test_latest_snapshot_on_or_before_trade_date(self):
        rows = [_grades("2026-11-01", buy=1, sell=9), _grades("2026-10-01", strong_buy=5, buy=4, hold=1),
                _grades("2026-09-01", sell=10)]
        signal = bl.consensus_signal(rows, "2026-10-16")
        self.assertEqual(signal, {"value": 0.9, "direction": "bullish", "as_of": "2026-10-01", "analysts": 10})

    def test_thresholds_and_missing_data(self):
        self.assertEqual(bl.consensus_signal([_grades("2026-10-01", buy=4, hold=6)], "2026-10-16")["direction"],
                         "neutral")
        self.assertEqual(bl.consensus_signal([_grades("2026-10-01", buy=2, hold=4, sell=2)], "2026-10-16")["direction"],
                         "bearish")
        self.assertIsNone(bl.consensus_signal([], "2026-10-16"))
        self.assertIsNone(bl.consensus_signal([_grades("2026-11-01", buy=3)], "2026-10-16"))
        self.assertIsNone(bl.consensus_signal([_grades("2026-10-01")], "2026-10-16"))


class ComputeBaselinesTest(unittest.TestCase):
    def test_uses_closes_before_trade_date_and_versions_result(self):
        seen = {}

        def closes(ticker, start, end):
            seen.update(ticker=ticker, start=start, end=end)
            return [100.0] * (bl.MOMENTUM_LOOKBACK + 1)

        result = bl.compute_baselines("AAA", "2026-10-16", get_closes=closes,
                                      get_grades=lambda t: [_grades("2026-10-01", buy=1)])
        self.assertEqual(seen["end"], "2026-10-16")
        self.assertLess(seen["start"], "2025-10-16")
        self.assertEqual(result["version"], bl.BASELINES_VERSION)
        self.assertEqual(result["momentum"]["direction"], "bearish")  # 0 涨幅不算看多
        self.assertEqual(result["consensus"]["direction"], "bullish")

    def test_errors_leave_result_unversioned(self):
        def boom(*_args):
            raise RuntimeError("FMP down")

        result = bl.compute_baselines("AAA", "2026-10-16", get_closes=boom, get_grades=lambda t: [])
        self.assertNotIn("version", result)
        self.assertIn("momentum", result["errors"])
        self.assertIsNone(result["consensus"])


if __name__ == "__main__":
    unittest.main()
