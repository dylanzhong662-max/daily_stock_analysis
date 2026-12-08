# -*- coding: utf-8 -*-
"""Tests for the symmetric TradingAgents debate patches."""

from __future__ import annotations

import unittest

from src.services import tradingagents_debate as db

_POINTS = "## 核心要点\n" + "\n".join(f"- 要点 {i}：营收同比 +{i}%（2026Q3，SEC）" for i in range(8))


def _speaker(label, seen):
    """Mimics the upstream bull/bear node: answers the opponent's latest argument and appends to history."""

    def node(state):
        debate = state["investment_debate_state"]
        seen.append({"history": debate.get("history", ""), "current": debate.get("current_response", "")})
        argument = f"{label} Analyst: turn{debate['count']}"
        own = "bull_history" if label == "Bull" else "bear_history"
        new = {
            "history": debate.get("history", "") + "\n" + argument,
            "bull_history": debate.get("bull_history", ""),
            "bear_history": debate.get("bear_history", ""),
            "current_response": argument,
            "count": debate["count"] + 1,
        }
        new[own] = debate.get(own, "") + "\n" + argument
        return {"investment_debate_state": new}

    return node


def _run_debate(rounds=2):
    db.set_debate_rounds(rounds)
    bull_seen, bear_seen = [], []
    bull, bear = db._wrap_bull(_speaker("Bull", bull_seen)), db._wrap_bear(_speaker("Bear", bear_seen))
    state = {"investment_debate_state": {"history": "", "bull_history": "", "bear_history": "",
                                         "current_response": "", "count": 0}}
    while state["investment_debate_state"]["count"] < 2 * rounds:
        # 与 ConditionalLogic.should_continue_debate 相同的轮转
        node = bear if state["investment_debate_state"]["current_response"].startswith("Bull") else bull
        state = {**state, **node(state)}
    return state["investment_debate_state"], bull_seen, bear_seen


class SymmetricDebateTest(unittest.TestCase):
    def tearDown(self):
        db.set_debate_rounds(db.DEFAULT_DEBATE_ROUNDS)

    def test_two_rounds_give_each_side_an_opening_and_a_rebuttal_with_equal_information(self):
        debate, bull_seen, bear_seen = _run_debate(2)
        # 空头独立开场：看不到多头开场
        self.assertEqual(bear_seen[0], {"history": "", "current": ""})
        # 多头反驳空头开场；空头反驳多头开场，且只看两份开场
        openings = "\nBull Analyst: turn0\nBear Analyst: turn1"
        self.assertEqual(bull_seen[1], {"history": openings, "current": "Bear Analyst: turn1"})
        self.assertEqual(bear_seen[1], {"history": openings, "current": "Bull Analyst: turn0"})
        self.assertEqual(debate["history"], openings + "\nBull Analyst: turn2\nBear Analyst: turn3")
        self.assertEqual(debate["bull_history"], "\nBull Analyst: turn0\nBull Analyst: turn2")
        self.assertEqual(debate["bear_history"], "\nBear Analyst: turn1\nBear Analyst: turn3")
        self.assertEqual(debate["count"], 4)

    def test_three_rounds_only_fix_the_opening(self):
        debate, _bull_seen, bear_seen = _run_debate(3)
        self.assertEqual(bear_seen[0]["history"], "")
        self.assertIn("Bull Analyst: turn2", bear_seen[1]["history"])  # 之后按原逻辑
        self.assertEqual(debate["count"], 6)


class ManagerTest(unittest.TestCase):
    def _state(self, ticker="GOOGL"):
        return {
            "company_of_interest": ticker, "trade_date": "2026-11-05",
            "market_report": "**Rating**: Sell\n正文\n" + _POINTS, "news_report": "**Rating**: Buy\n没有要点的报告",
            "investment_debate_state": {"history": "orig", "bull_history": "\nBull Analyst: up",
                                        "bear_history": "\nBear Analyst: down", "count": 4},
        }

    def test_history_is_rewritten_for_the_call_and_restored_after(self):
        seen = {}

        def node(state):
            seen["history"] = state["investment_debate_state"]["history"]
            return {"investment_debate_state": dict(state["investment_debate_state"]), "investment_plan": "p"}

        result = db._wrap_manager(node)(self._state())
        self.assertTrue(seen["history"].startswith(db.MANAGER_BRIEF))
        self.assertIn("技术面分析师", seen["history"])
        self.assertNotIn("新闻面分析师", seen["history"])  # 没有要点就不列
        self.assertIn("分析师给出的倾向：技术面 Sell，新闻面 Buy", seen["history"])
        self.assertIn("Bull Analyst: up", seen["history"])
        self.assertIn("Bear Analyst: down", seen["history"])
        self.assertEqual(result["investment_debate_state"]["history"], "orig")
        self.assertEqual(result["investment_plan"], "p")

    def test_side_order_is_stable_per_ticker_and_date_and_varies_across_them(self):
        firsts = set()
        for ticker in ("GOOGL", "INTC", "SKHY", "AAPL", "MSFT", "NVDA", "AMZN", "META"):
            history = db.manager_history(self._state(ticker))
            self.assertEqual(history, db.manager_history(self._state(ticker)))
            firsts.add(history.index("多头研究员") < history.index("空头研究员"))
        self.assertEqual(firsts, {True, False})


class TraderTest(unittest.TestCase):
    def test_rating_line_keeps_the_five_level_meaning(self):
        self.assertEqual(db.rating_line("**Recommendation**: Underweight\n\n**Rationale**: x"),
                         "**研究经理评级**：Underweight（减持：偏空，降低仓位，不等于清仓）")
        self.assertIsNone(db.rating_line("no rating here"))
        node = db._wrap_trader(lambda state: {"messages": [], "trader_investment_plan": "**Action**: Sell"})
        result = node({"investment_plan": "**Recommendation**: Overweight"})
        self.assertTrue(result["trader_investment_plan"].startswith("**研究经理评级**：Overweight"))
        self.assertIn("**Action**: Sell", result["trader_investment_plan"])
        untouched = db._wrap_trader(lambda state: {"trader_investment_plan": "x"})({"investment_plan": ""})
        self.assertEqual(untouched["trader_investment_plan"], "x")

    def test_factory_wrapping_is_idempotent(self):
        def factory(llm):
            return lambda state: {"trader_investment_plan": "x"}

        once = db._wrap_factory(factory, db._wrap_trader)
        self.assertIs(db._wrap_factory(once, db._wrap_trader), once)


if __name__ == "__main__":
    unittest.main()
