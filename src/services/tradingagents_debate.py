# -*- coding: utf-8 -*-
"""TradingAgents 研究辩论去偏：多空对称、研究经理按证据裁决、评级档位不丢失。

上游流程是"多头开场 → 空头反驳 → 研究经理"：空头总是最后发言且直接针对多头，研究经理只看
辩论记录；交易员又把 Underweight 当成 Sell。实测 82 份报告里 54 份最终评级比分析师平均更空。

本模块在 ``tradingagents.graph.setup`` 的命名空间里包装节点工厂（不改 TradingAgents 包）：

- **对称辩论**（2 轮 = 4 次发言）：多头开场 → 空头独立开场（看不到多头）→ 多头反驳空头开场 →
  空头反驳多头开场（只看两份开场）。双方各一次开场、一次反驳，信息相同。轮数 ≥3 时只修第一轮。
- **研究经理**：辩论按方分组、哪方在前由 ``hash(ticker, trade_date)`` 决定（同股同日可复现），
  前面附 4 位分析师的核心要点和裁决说明；调用后恢复原历史，保存的报告不变。
- **交易员**：输出最前面加一行研究经理的 5 档评级及含义（Underweight＝减持，不等于清仓），
  风控三方与组合经理据此讨论；交易员自己的 Buy/Hold/Sell 不变。
"""

from __future__ import annotations

import functools
import hashlib
import logging
import re
import threading
from typing import Any, Callable, Dict, Optional

from src.services.tradingagents_focus import extract_key_points

logger = logging.getLogger(__name__)

DEFAULT_DEBATE_ROUNDS = 2
_OPENINGS_KEY = "dsa_openings"
_BULL_OPENING_KEY = "dsa_bull_opening"
_MARK = "_dsa_debate_patched"
_lock = threading.Lock()
# 由 analyze() 在建图前写入；只影响对称逻辑在第几轮生效
_debate_rounds = DEFAULT_DEBATE_ROUNDS

RATING_MEANINGS = {
    "buy": "买入：看多论据明显占优，建立或加大仓位",
    "overweight": "增持：偏多，逐步提高仓位",
    "hold": "持有：多空大致平衡，维持现有仓位",
    "underweight": "减持：偏空，降低仓位，不等于清仓",
    "sell": "卖出：看空论据明显占优，清仓或回避",
}
_RECOMMENDATION_RE = re.compile(r"\*\*(?:Recommendation|Rating)\*\*\s*[:：]\s*\**\s*([A-Za-z]+)")
_ANALYST_REPORTS = (
    ("技术面", "market_report"), ("情绪面", "sentiment_report"),
    ("新闻面", "news_report"), ("基本面", "fundamentals_report"),
)
MANAGER_BRIEF = (
    "【裁决说明（系统附加）】下面多空双方的发言按方分组，先后顺序是随机排的，不代表哪一方更有分量，"
    "最后出现的论点也不应因此获得更多权重。请用分析师核心要点核对双方论据：以证据的质量、能否核实、"
    "与本股的相关程度来裁决；结论档位要与双方论据强弱的差距相符，冲突本身不是选择任何一档的理由。\n"
    "你只判断方向和强度：仓位上限、止损、波动和尾部风险由后面的风控团队和组合经理负责，"
    "不要为了“稳妥起见”下调一档，否则同一份风险会被重复扣减。基本面与技术面方向相反、"
    "且各有可核实证据时，属于多空平衡，Hold 是合理结论；只有一方在决定本股走势的关键问题上明显占优，"
    "才选 Overweight/Underweight，压倒性占优才选 Buy/Sell。"
    "如果你的结论与多数分析师的倾向相反，必须写明是哪条可核实的证据推翻了它们。"
)
_ANALYST_RATING_RE = re.compile(r"\*\*(?:Rating|Recommendation|Action)\*\*\s*[:：]\s*\**\s*([A-Za-z][A-Za-z ]*[A-Za-z])")


def _mark(func: Callable) -> Callable:
    setattr(func, _MARK, True)
    return func


def set_debate_rounds(rounds: int) -> None:
    global _debate_rounds
    _debate_rounds = max(1, int(rounds or DEFAULT_DEBATE_ROUNDS))


def _with_debate(state: Dict[str, Any], debate: Dict[str, Any]) -> Dict[str, Any]:
    view = dict(state)
    view["investment_debate_state"] = debate
    return view


def _argument(result: Dict[str, Any]) -> str:
    return (result.get("investment_debate_state") or {}).get("current_response", "")


def _wrap_bull(node: Callable) -> Callable:
    @functools.wraps(node)
    def bull_node(state):
        debate = state["investment_debate_state"]
        result = node(state)
        if _debate_rounds >= 2 and debate.get("count") == 2:
            # 进入反驳轮：记下双方开场，空头反驳时只看这些
            new = dict(result["investment_debate_state"])
            new[_OPENINGS_KEY] = debate.get("history", "")
            new[_BULL_OPENING_KEY] = (debate.get("bull_history") or "").strip()
            result = {**result, "investment_debate_state": new}
        return result

    return _mark(bull_node)


def _wrap_bear(node: Callable) -> Callable:
    @functools.wraps(node)
    def bear_node(state):
        debate = state["investment_debate_state"]
        count = debate.get("count")
        if count == 1:
            # 空头独立开场：看不到多头的开场
            view = {**debate, "history": "", "current_response": ""}
        elif count == 3 and _debate_rounds == 2 and debate.get(_OPENINGS_KEY) is not None:
            # 空头反驳多头的开场，和多头反驳空头开场时的信息对等
            view = {**debate, "history": debate[_OPENINGS_KEY], "current_response": debate.get(_BULL_OPENING_KEY, "")}
        else:
            return node(state)
        result = node(_with_debate(state, view))
        argument = _argument(result)
        new = dict(result["investment_debate_state"])
        new.update(
            history=(debate.get("history") or "") + "\n" + argument,
            bull_history=debate.get("bull_history", ""),
            bear_history=(debate.get("bear_history") or "") + "\n" + argument,
        )
        for key in (_OPENINGS_KEY, _BULL_OPENING_KEY):
            if key in debate:
                new[key] = debate[key]
        return {**result, "investment_debate_state": new}

    return _mark(bear_node)


def bull_first(ticker: str, trade_date: str) -> bool:
    return hashlib.sha256(f"{ticker}|{trade_date}".encode()).digest()[0] % 2 == 0


def manager_history(state: Dict[str, Any]) -> str:
    """研究经理读到的“辩论记录”：裁决说明 + 分析师要点 + 按方分组的发言。"""
    debate = state["investment_debate_state"]
    points, stances = [], []
    for label, key in _ANALYST_REPORTS:
        report = state.get(key) or ""
        extracted = extract_key_points(report)
        if extracted:
            points.append(f"#### {label}分析师\n{extracted}")
        rating = _ANALYST_RATING_RE.search(report)
        if rating:
            stances.append(f"{label} {rating.group(1).strip()}")
    sides = [("多头研究员的发言（开场与反驳）", debate.get("bull_history", "")),
             ("空头研究员的发言（开场与反驳）", debate.get("bear_history", ""))]
    if not bull_first(str(state.get("company_of_interest", "")), str(state.get("trade_date", ""))):
        sides.reverse()
    parts = [MANAGER_BRIEF]
    if stances:
        parts.append("分析师给出的倾向：" + "，".join(stances))
    if points:
        parts.append("### 分析师核心要点（核对论据用）\n" + "\n\n".join(points))
    parts.extend(f"### {title}\n{(body or '').strip() or '（无）'}" for title, body in sides)
    return "\n\n".join(parts)


def _wrap_manager(node: Callable) -> Callable:
    @functools.wraps(node)
    def manager_node(state):
        debate = state["investment_debate_state"]
        result = node(_with_debate(state, {**debate, "history": manager_history(state)}))
        new = dict(result.get("investment_debate_state") or debate)
        new["history"] = debate.get("history", "")
        return {**result, "investment_debate_state": new}

    return _mark(manager_node)


def rating_line(investment_plan: Optional[str]) -> Optional[str]:
    match = _RECOMMENDATION_RE.search(investment_plan or "")
    if not match:
        return None
    rating = match.group(1).strip()
    meaning = RATING_MEANINGS.get(rating.lower())
    return f"**研究经理评级**：{rating}（{meaning}）" if meaning else None


def _wrap_trader(node: Callable) -> Callable:
    @functools.wraps(node)
    def trader_node(state):
        result = node(state)
        line = rating_line(state.get("investment_plan"))
        plan = result.get("trader_investment_plan")
        if line and isinstance(plan, str):
            result = {**result, "trader_investment_plan": f"{line}\n\n{plan}"}
        return result

    return _mark(trader_node)


def _wrap_factory(factory: Callable, wrap_node: Callable) -> Callable:
    if getattr(factory, _MARK, False):
        return factory

    @functools.wraps(factory)
    def create(*args, **kwargs):
        return wrap_node(factory(*args, **kwargs))

    return _mark(create)


def install_debate_patches(rounds: int = DEFAULT_DEBATE_ROUNDS) -> None:
    """包装建图用的节点工厂（幂等）；须在创建 TradingAgentsGraph 之前调用。"""
    from tradingagents.graph import setup

    with _lock:
        set_debate_rounds(rounds)
        setup.create_bull_researcher = _wrap_factory(setup.create_bull_researcher, _wrap_bull)
        setup.create_bear_researcher = _wrap_factory(setup.create_bear_researcher, _wrap_bear)
        setup.create_research_manager = _wrap_factory(setup.create_research_manager, _wrap_manager)
        setup.create_trader = _wrap_factory(setup.create_trader, _wrap_trader)
