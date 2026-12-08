# -*- coding: utf-8 -*-
"""TradingAgents 上下文聚焦：每个角色只读和自己判断相关的内容。

- **分析师写「核心要点」**：4 位分析师的报告末尾加一节 ``## 核心要点``（≤8 条可核对的事实/判断 + 倾向）。
- **下游只读要点**：多空研究员与 3 位风控读到的分析师报告换成这一节；找不到要点时回退为原文。
  交易员仍读完整技术面报告（要用价位），保存的报告不变。
- **工具去重控量**：全球新闻最多 15 条；参考块已覆盖的 Polymarket 主题不再重复查询；
  K 线只给最近 180 天；技术指标去掉非交易日行、数值保留有限精度。

补丁是进程级、幂等的；在 ``install_fmp_vendor`` / ``install_quality_patches`` 之后安装，
才能一并包装后注册的 vendor 实现。
"""

from __future__ import annotations

import functools
import importlib
import logging
import re
import threading
from datetime import date, timedelta
from typing import Any, Callable, Iterable, List, Optional, Set

logger = logging.getLogger(__name__)

PIPELINE_VERSION = "balanced-focus-v2"
KEY_POINTS_TITLE = "核心要点"
KEY_POINTS_INSTRUCTION = (
    "\n\nEnd the report with a section titled exactly `## 核心要点`: at most 8 bullets, each one checkable fact or "
    "judgement with its number, date and data source; the last bullet states this report's stance "
    "(看多 / 中性 / 看空) and the main reason. Later roles read only this section, so put every point that "
    "matters for the decision in it."
)
DIGEST_NOTE = "（以上是分析师报告的核心要点；完整报告由该分析师撰写。）"
MIN_KEY_POINTS_CHARS = 200
GLOBAL_NEWS_MAX = 15
STOCK_DATA_MAX_DAYS = 180

_ANALYST_MODULES = (
    "tradingagents.agents.analysts.market_analyst",
    "tradingagents.agents.analysts.sentiment_analyst",
    "tradingagents.agents.analysts.news_analyst",
    "tradingagents.agents.analysts.fundamentals_analyst",
)
# 读分析师报告、但只需要要点的角色（交易员读完整技术面报告，组合经理不读分析师报告）
_DIGEST_MODULES = (
    "tradingagents.agents.researchers.bull_researcher",
    "tradingagents.agents.researchers.bear_researcher",
    "tradingagents.agents.risk_mgmt.aggressive_debator",
    "tradingagents.agents.risk_mgmt.conservative_debator",
    "tradingagents.agents.risk_mgmt.neutral_debator",
)
_MARK = "_dsa_focus_patched"
_lock = threading.Lock()

# 本次研究参考块用到的 Polymarket 主题；同一时间只跑一个研究
_reference_topics: List[str] = []


def _mark(func: Callable) -> Callable:
    setattr(func, _MARK, True)
    return func


def _is_patched(func: Any) -> bool:
    return bool(getattr(func, _MARK, False))


# ---------------------------------------------------------------------------
# 核心要点
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s*(.+?)\s*$", re.M)


def extract_key_points(report: Optional[str]) -> Optional[str]:
    """报告里 ``核心要点`` 一节（到下一个同级或更高级标题为止）；没有或太短时返回 None。"""
    text = report or ""
    headings = list(_HEADING_RE.finditer(text))
    for index, match in enumerate(headings):
        if KEY_POINTS_TITLE not in match.group(2) and "key points" not in match.group(2).lower():
            continue
        level = len(match.group(1))
        end = len(text)
        for later in headings[index + 1:]:
            if len(later.group(1)) <= level:
                end = later.start()
                break
        body = text[match.end():end].strip()
        return body if len(body) >= MIN_KEY_POINTS_CHARS else None
    return None


def digest_report(text: Optional[str], source: str, original: Callable[[Optional[str], str], str]) -> str:
    """下游角色读到的分析师报告：要点 + 说明；没有要点时用原函数（原文或“未产出”标记）。"""
    points = extract_key_points(text)
    if points is None:
        return original(text, source)
    return f"{points}\n\n{DIGEST_NOTE}"


def _install_key_points() -> None:
    for name in _ANALYST_MODULES:
        module = importlib.import_module(name)
        original = module.get_language_instruction
        if _is_patched(original):
            continue

        def with_key_points(_original=original) -> str:
            return _original() + KEY_POINTS_INSTRUCTION

        module.get_language_instruction = _mark(with_key_points)


def _install_digests() -> None:
    for name in _DIGEST_MODULES:
        module = importlib.import_module(name)
        original = module.report_or_absent
        if _is_patched(original):
            continue

        def digested(text, source, _original=original):
            return digest_report(text, source, _original)

        module.report_or_absent = _mark(digested)


# ---------------------------------------------------------------------------
# 工具去重控量
# ---------------------------------------------------------------------------

_STOPWORDS = {"the", "us", "u.s.", "of", "in", "on", "a", "an", "and", "or", "to", "by", "for", "will", "2025", "2026",
              "2027", "2028"}


def _topic_tokens(topic: str) -> Set[str]:
    return {t for t in re.findall(r"[a-z0-9.]+", (topic or "").lower()) if t not in _STOPWORDS and not t.isdigit()}


def set_reference_topics(topics: Iterable[str]) -> None:
    """登记本次研究参考块用到的主题（空列表表示没有参考块）。"""
    global _reference_topics
    _reference_topics = [t for t in topics if t]


def covered_by_reference(topic: str) -> Optional[str]:
    """查询主题与参考块某个主题互相包含（去掉年份等虚词后）时，返回那个参考主题。"""
    asked = _topic_tokens(topic)
    if not asked:
        return None
    for ref in _reference_topics:
        tokens = _topic_tokens(ref)
        if tokens and (tokens <= asked or asked <= tokens):
            return ref
    return None


def _arg(args: tuple, kwargs: dict, index: int, name: str) -> Any:
    return kwargs[name] if name in kwargs else (args[index] if len(args) > index else None)


def _set_arg(args: tuple, kwargs: dict, index: int, name: str, value: Any) -> tuple:
    if name in kwargs or len(args) <= index:
        kwargs[name] = value
        return args
    return args[:index] + (value,) + args[index + 1:]


def _wrap_global_news(impl: Callable) -> Callable:
    @functools.wraps(impl)
    def wrapper(*args, **kwargs):
        limit = _arg(args, kwargs, 2, "limit")
        if isinstance(limit, int) and limit > GLOBAL_NEWS_MAX:
            args = _set_arg(args, kwargs, 2, "limit", GLOBAL_NEWS_MAX)
        return impl(*args, **kwargs)

    return _mark(wrapper)


def _wrap_prediction_markets(impl: Callable) -> Callable:
    @functools.wraps(impl)
    def wrapper(*args, **kwargs):
        topic = str(_arg(args, kwargs, 0, "topic") or "")
        ref = covered_by_reference(topic)
        if ref:
            return (f"Prediction-market odds for '{topic}' are already in the Polymarket reference block of your "
                    f"instructions (topic '{ref}'). Use that block instead of querying again.")
        return impl(*args, **kwargs)

    return _mark(wrapper)


def _wrap_stock_data(impl: Callable) -> Callable:
    @functools.wraps(impl)
    def wrapper(*args, **kwargs):
        start, end = _arg(args, kwargs, 1, "start_date"), _arg(args, kwargs, 2, "end_date")
        note = ""
        try:
            floor = (date.fromisoformat(str(end)[:10]) - timedelta(days=STOCK_DATA_MAX_DAYS)).isoformat()
            if str(start)[:10] < floor:
                args = _set_arg(args, kwargs, 1, "start_date", floor)
                note = (f"# Trimmed to the last {STOCK_DATA_MAX_DAYS} calendar days ({floor} to {str(end)[:10]}); "
                        f"requested from {str(start)[:10]}. Indicators and the verified snapshot cover longer "
                        f"history.\n")
        except (TypeError, ValueError):
            pass
        result = impl(*args, **kwargs)
        return note + result if note and isinstance(result, str) else result

    return _mark(wrapper)


_NON_TRADING_RE = re.compile(r"^\d{4}-\d{2}-\d{2}: N/A: Not a trading day.*\n?", re.M)
_VALUE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}): (-?\d+\.\d+(?:[eE]-?\d+)?)[ \t]*$", re.M)


def _round_value(match: "re.Match") -> str:
    value = float(match.group(2))
    text = f"{value:.2f}" if abs(value) >= 10 else f"{value:.4g}"
    return f"{match.group(1)}: {text}"


_DATE_ROW_RE = re.compile(r"^\d{4}-\d{2}-\d{2}: ", re.M)


def denoise_indicator(text: str) -> str:
    """去掉非交易日的 N/A 行，数值保留 2 位小数（绝对值 <10 时 4 位有效数字）。

    整段都是“非交易日”（行情没取到时上游会这样输出）就原样返回，不把“没有数据”删成一张空表。
    """
    if not isinstance(text, str):
        return text
    kept = _NON_TRADING_RE.sub("", text)
    if not _DATE_ROW_RE.search(kept):
        return text
    return _VALUE_RE.sub(_round_value, kept)


def _wrap_indicators(impl: Callable) -> Callable:
    @functools.wraps(impl)
    def wrapper(*args, **kwargs):
        return denoise_indicator(impl(*args, **kwargs))

    return _mark(wrapper)


_TOOL_WRAPPERS = {
    "get_global_news": _wrap_global_news,
    "get_prediction_markets": _wrap_prediction_markets,
    "get_stock_data": _wrap_stock_data,
    "get_indicators": _wrap_indicators,
}


def _install_tool_wrappers() -> None:
    from tradingagents.dataflows import router

    for method, wrap in _TOOL_WRAPPERS.items():
        for vendor, impl in list(router.VENDOR_METHODS.get(method, {}).items()):
            if isinstance(impl, list):
                if impl and callable(impl[0]) and not _is_patched(impl[0]):
                    router.VENDOR_METHODS[method][vendor] = [wrap(impl[0]), *impl[1:]]
            elif callable(impl) and not _is_patched(impl):
                router.VENDOR_METHODS[method][vendor] = wrap(impl)


def install_focus_patches() -> None:
    """安装全部聚焦补丁（幂等；每次研究前调用，补包装之后才注册的 vendor 实现）。"""
    with _lock:
        _install_key_points()
        _install_digests()
        _install_tool_wrappers()
