# -*- coding: utf-8 -*-
"""TradingAgents 评级的对照基线：同一只股票、同一天，用简单方法给出的看多/看空方向。

成绩单拿 TradingAgents 的"看多−看空差"和基线比，判断多智能体研究是否比简单方法强：

- **动量（12-1 月）**：研究日前一个交易日往回数，``close[t-21] / close[t-252] - 1``，
  大于 0 看多，否则看空。只用研究日之前的收盘价，没有前视。
- **分析师共识**：FMP ``grades-historical`` 月度快照里，取 ``date <= 研究日`` 的最近一份，
  净分 = (强买 + 买 − 卖 − 强卖) / 总人数；≥0.5 看多，≤0 看空，其余中性。
  华尔街评级整体偏多，所以阈值取 0.5 而不是 0。

没有足够历史（新股）、没有分析师覆盖（ETF）时基线记 None，不再重试；
行情或接口报错时不写版本号，下次评估重算。
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any, Callable, Dict, Iterable, Optional

logger = logging.getLogger(__name__)

BASELINES_VERSION = "baselines-v1"
BASELINE_NAMES = ("momentum", "consensus")
MOMENTUM_LOOKBACK = 252
MOMENTUM_SKIP = 21
# 252 个交易日约 366 个自然日，多取一些覆盖节假日
_MOMENTUM_CALENDAR_DAYS = 420
CONSENSUS_BULLISH = 0.5
CONSENSUS_BEARISH = 0.0


def momentum_signal(closes: Iterable[float]) -> Optional[Dict[str, Any]]:
    """``closes`` 为研究日之前的收盘价（按时间升序）。"""
    values = [float(v) for v in closes]
    if len(values) < MOMENTUM_LOOKBACK + 1:
        return None
    past, recent = values[-(MOMENTUM_LOOKBACK + 1)], values[-(MOMENTUM_SKIP + 1)]
    if past <= 0:
        return None
    value = recent / past - 1
    return {"value": round(value, 4), "direction": "bullish" if value > 0 else "bearish"}


def consensus_signal(rows: Iterable[Dict[str, Any]], trade_date: str) -> Optional[Dict[str, Any]]:
    eligible = [r for r in rows if str(r.get("date") or "")[:10] and str(r.get("date"))[:10] <= trade_date]
    if not eligible:
        return None
    row = max(eligible, key=lambda r: str(r.get("date"))[:10])

    def count(name: str) -> int:
        try:
            return int(row.get(f"analystRatings{name}") or 0)
        except (TypeError, ValueError):
            return 0

    strong_buy, buy, hold = count("StrongBuy"), count("Buy"), count("Hold")
    sell, strong_sell = count("Sell"), count("StrongSell")
    total = strong_buy + buy + hold + sell + strong_sell
    if total == 0:
        return None
    net = (strong_buy + buy - sell - strong_sell) / total
    if net >= CONSENSUS_BULLISH:
        direction = "bullish"
    elif net <= CONSENSUS_BEARISH:
        direction = "bearish"
    else:
        direction = "neutral"
    return {"value": round(net, 3), "direction": direction, "as_of": str(row.get("date"))[:10], "analysts": total}


def compute_baselines(ticker: str, trade_date: str, *,
                      get_closes: Callable[[str, str, str], Any],
                      get_grades: Callable[[str], Iterable[Dict[str, Any]]]) -> Dict[str, Any]:
    """返回 ``{"momentum": ..., "consensus": ..., ["version"]}``；有报错的基线写进 ``errors``，不带版本号。"""
    result: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    start = (date.fromisoformat(trade_date) - timedelta(days=_MOMENTUM_CALENDAR_DAYS)).isoformat()
    try:
        # get_closes 的结束日是开区间：只取研究日之前的收盘价
        result["momentum"] = momentum_signal(list(get_closes(ticker, start, trade_date)))
    except Exception as exc:  # 行情暂时取不到，下次再算
        errors["momentum"] = f"{type(exc).__name__}: {exc}"[:200]
    try:
        result["consensus"] = consensus_signal(get_grades(ticker) or [], trade_date)
    except Exception as exc:
        errors["consensus"] = f"{type(exc).__name__}: {exc}"[:200]
    if errors:
        result["errors"] = errors
    else:
        result["version"] = BASELINES_VERSION
    return result


def build_baselines_fn() -> Callable[[str, str], Dict[str, Any]]:
    """接 FMP：评估上下文里用的基线回调（调用前 FMP vendor 已安装）。"""
    from src.services.tradingagents_fmp import get_analyst_grades_history, get_closes

    return lambda ticker, trade_date: compute_baselines(
        ticker, trade_date, get_closes=get_closes, get_grades=get_analyst_grades_history)
