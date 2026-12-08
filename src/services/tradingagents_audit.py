# -*- coding: utf-8 -*-
"""TradingAgents 研究的数据审计：拿工具原始返回核对报告里驱动决策的数字。

研究中的模型只读到上游角色的转述（分析师报告、核心要点），数字在转述中可能被读错、算错或编出来。
审计在研究结束后进行，只做标注、不改评级：

1. **采集**：``ToolRecorder`` 作为 LangChain 回调挂到图上，记下每次工具调用的名字、参数和原始输出，
   写到 ``0_reference/tool_outputs.json``（不开审计也采集，便于排查）。
2. **核对**：另一个模型（沿用离线评审的模型配置，与研究用的模型不同）在全新上下文里只看
   原始数据和组合经理 / 研究经理 / 交易员报告及分析师要点，抽出最多 15 条驱动决策的数字，
   逐条标 verified / mismatch / unsupported，并引用原始数据原文。
3. **反编造**：verified / mismatch 的引用必须能在原始输出里按字符串找到，找不到降级为 unsupported。

结果写到 ``0_reference/audit.json`` 和 ``audit.md``（网页「数据审计」一节）。
``TRADINGAGENTS_AUDIT_ENABLED=true`` 时启用；审计失败只记日志，不影响研究结果。
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError:  # TradingAgents（及 LangChain）未安装时模块仍可导入
    BaseCallbackHandler = object  # type: ignore[misc,assignment]

logger = logging.getLogger(__name__)

AUDIT_ENABLED_ENV = "TRADINGAGENTS_AUDIT_ENABLED"
# prompt、证据打包或反编造规则改动时升版本；评估按版本写 Langfuse 分数
AUDIT_VERSION = "audit-v1"
TOOL_OUTPUTS_FILE = "0_reference/tool_outputs.json"
AUDIT_JSON_FILE = "0_reference/audit.json"
AUDIT_MD_FILE = "0_reference/audit.md"

STORED_OUTPUT_LIMIT = 40_000
EVIDENCE_ITEM_LIMIT = 12_000
EVIDENCE_TOTAL_LIMIT = 120_000
REPORT_TEXT_LIMIT = 8_000
MAX_CLAIMS = 15
STATUSES = ("verified", "mismatch", "unsupported")
DOWNGRADE_NOTE = "引用未在原始数据中找到，已降级"

# 证据排序：数值密集、最常被引用的工具在前；K 线原始行最占篇幅、快照已覆盖，放最后
_TOOL_PRIORITY = {
    "get_verified_market_snapshot": 0, "get_income_statement": 0, "get_balance_sheet": 0,
    "get_cashflow": 0, "get_fundamentals": 0,
    "get_macro_indicators": 1, "get_insider_transactions": 1, "get_indicators": 1,
    "get_news": 2, "get_global_news": 2, "get_prediction_markets": 2,
    "get_stock_data": 4,
}
_DEFAULT_PRIORITY = 3

# 被审计的报告：(角色, 相对路径, 是否只取核心要点)
AUDITED_SECTIONS = (
    ("portfolio manager", "5_portfolio/decision.md", False),
    ("research manager", "2_research/manager.md", False),
    ("trader", "3_trading/trader.md", False),
    ("market analyst", "1_analysts/market.md", True),
    ("sentiment analyst", "1_analysts/sentiment.md", True),
    ("news analyst", "1_analysts/news.md", True),
    ("fundamentals analyst", "1_analysts/fundamentals.md", True),
)


def audit_enabled() -> bool:
    return (os.environ.get(AUDIT_ENABLED_ENV) or "").strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# 1. 采集工具原始返回
# ---------------------------------------------------------------------------

def _plain_inputs(inputs: Any, input_str: str) -> Any:
    """工具参数只留标量（InjectedState 等注入参数可能带着整份图状态）。"""
    if not isinstance(inputs, dict):
        return (input_str or "")[:500]
    plain = {}
    for key, value in inputs.items():
        if isinstance(value, (int, float, bool)) or value is None:
            plain[key] = value
        elif isinstance(value, str):
            plain[key] = value[:200]
    return plain


def _output_text(output: Any) -> str:
    content = getattr(output, "content", output)
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(content)


class ToolRecorder(BaseCallbackHandler):
    """记下每次工具调用（名字、参数、原始输出）；回调里的任何异常都不影响研究。"""

    raise_error = False

    def __init__(self) -> None:
        super().__init__()
        self.calls: List[Dict[str, Any]] = []
        self._pending: Dict[Any, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
        try:
            name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
            with self._lock:
                self._pending[run_id] = {"tool": str(name), "input": _plain_inputs(inputs, input_str)}
        except Exception as exc:
            logger.debug("[TradingAgents/audit] tool start not recorded: %s", exc)

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._finish(run_id, lambda: _output_text(output))

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, lambda: f"ERROR: {type(error).__name__}: {error}"[:2000])

    def _finish(self, run_id: Any, text) -> None:
        try:
            with self._lock:
                call = self._pending.pop(run_id, None)
                if call is not None:
                    call["output"] = text()
                    self.calls.append(call)
        except Exception as exc:
            logger.debug("[TradingAgents/audit] tool end not recorded: %s", exc)


def attach_recorder(graph: Any, recorder: ToolRecorder) -> bool:
    """把采集回调挂到图的调用配置上（与 Langfuse 回调同一方式，可叠加）。"""
    propagator = getattr(graph, "propagator", None)
    original = getattr(propagator, "get_graph_args", None)
    if original is None:
        logger.info("[TradingAgents/audit] graph has no propagator.get_graph_args; tool outputs not recorded")
        return False

    def get_graph_args(callbacks: Optional[List[Any]] = None):
        return original(callbacks=[*(callbacks or []), recorder])

    propagator.get_graph_args = get_graph_args
    return True


def write_tool_outputs(report_dir: Path, calls: List[Dict[str, Any]]) -> Optional[Path]:
    if not calls:
        return None
    stored = []
    for call in calls:
        output = call.get("output") or ""
        stored.append({"tool": call.get("tool"), "input": call.get("input"),
                       "output": output[:STORED_OUTPUT_LIMIT], "truncated": len(output) > STORED_OUTPUT_LIMIT})
    path = report_dir / TOOL_OUTPUTS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stored, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 2. 证据与待审文本
# ---------------------------------------------------------------------------

def _call_label(call: Dict[str, Any]) -> str:
    args = call.get("input")
    if isinstance(args, dict):
        shown = ", ".join(f"{k}={v}" for k, v in args.items())
    else:
        shown = str(args or "")
    return f"{call.get('tool')}({shown[:160]})"


def build_evidence(calls: List[Dict[str, Any]], *, item_limit: int = EVIDENCE_ITEM_LIMIT,
                   total_limit: int = EVIDENCE_TOTAL_LIMIT) -> Tuple[str, List[str]]:
    """按优先级拼接工具输出（同名同输出只留一份）；返回 (证据文本, 被截断/略去的说明)。"""
    seen = set()
    unique = []
    for call in calls:
        key = (call.get("tool"), call.get("output"))
        if key not in seen:
            seen.add(key)
            unique.append(call)
    ordered = sorted(enumerate(unique), key=lambda pair: (_TOOL_PRIORITY.get(pair[1].get("tool"), _DEFAULT_PRIORITY),
                                                          pair[0]))
    parts: List[str] = []
    notes: List[str] = []
    used = 0
    for index, (_, call) in enumerate(ordered, start=1):
        label = f"E{index}"
        output = call.get("output") or ""
        if used >= total_limit:
            notes.append(f"{label} {_call_label(call)} omitted entirely (evidence budget reached)")
            continue
        room = min(item_limit, total_limit - used)
        body = output[:room]
        if len(output) > room:
            notes.append(f"{label} {_call_label(call)} clipped: showing {room} of {len(output)} characters")
            body += "\n[...clipped]"
        parts.append(f"### [{label}] {_call_label(call)}\n{body}")
        used += len(body)
    return "\n\n".join(parts), notes


def audited_text(report_dir: Path) -> str:
    """组合经理 / 研究经理 / 交易员全文 + 分析师核心要点。"""
    from src.services.tradingagents_focus import extract_key_points

    parts = []
    for role, relative, key_points_only in AUDITED_SECTIONS:
        try:
            body = (report_dir / relative).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if key_points_only:
            body = extract_key_points(body) or ""
        if body:
            clipped = body[:REPORT_TEXT_LIMIT] + ("\n[...truncated]" if len(body) > REPORT_TEXT_LIMIT else "")
            parts.append(f"## {role}{' (key points)' if key_points_only else ''}\n{clipped}")
    return "\n\n".join(parts)


AUDIT_PROMPT = """You audit an AI equity research report against the raw tool outputs its analysts received. \
You did not write the report. The user message has EVIDENCE (raw tool outputs, each labelled [E<n>]), CLIPPED \
(evidence items that were cut short or left out) and REPORT (the portfolio manager, research manager and trader \
texts, plus each analyst's key points).

1. From REPORT pick at most 15 factual numeric claims that drive the final decision: current price and price \
levels taken from data, growth rates, margins, valuation multiples, financial figures, event dates, macro \
figures. Prefer claims made by the portfolio manager and research manager. Skip the team's own plans and \
opinions (price targets, stops, entry zones, position sizes, probability guesses) and numbers the report itself \
labels as estimates.
2. Give each claim a status:
   - "verified": EVIDENCE states the same value (allow rounding: within 0.5 percentage points for percentages, \
within 1% relative for other figures), or it follows from EVIDENCE values by simple arithmetic (show it in "note").
   - "mismatch": EVIDENCE states a different value for the same metric and period. Put the value EVIDENCE \
supports in "correct_value".
   - "unsupported": the value cannot be found in or derived from EVIDENCE. If the figure could sit in a part \
listed under CLIPPED, use "unsupported", never "mismatch".
3. For "verified" and "mismatch", "quote" must be copied character for character from one line of EVIDENCE \
(at most 200 characters); it is checked by exact string matching. Leave "quote" empty for "unsupported".

Write "claim", "note" and "summary" in Chinese. Return JSON only:
{"claims": [{"claim": "<fragment of REPORT, at most 160 characters>", "role": "<role that made the claim>", \
"value": "<the number as cited>", "status": "verified|mismatch|unsupported", "evidence_id": "E<n> or empty", \
"quote": "...", "correct_value": "", "note": "<at most one sentence>"}], "summary": "<at most two sentences>"}"""


def audit_input(report_dir: Path, calls: List[Dict[str, Any]], ticker: str, trade_date: str) -> Optional[str]:
    report = audited_text(report_dir)
    if not report:
        return None
    evidence, notes = build_evidence(calls)
    clipped = "\n".join(f"- {n}" for n in notes) if notes else "- none"
    return (f"Ticker: {ticker}\nAnalysis date: {trade_date}\n\nEVIDENCE\n{evidence}\n\nCLIPPED\n{clipped}"
            f"\n\nREPORT\n{report}")


# ---------------------------------------------------------------------------
# 3. 解析与反编造
# ---------------------------------------------------------------------------

def parse_audit_output(raw: str) -> Optional[Dict[str, Any]]:
    """解析审计 JSON；结构不对时返回 None（不写结果）。"""
    try:
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.M).strip())
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        return None
    claims = []
    for item in data["claims"][:MAX_CLAIMS]:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "").strip().lower()
        claims.append({
            "claim": str(item.get("claim") or "")[:300],
            "role": str(item.get("role") or "")[:60],
            "value": str(item.get("value") or "")[:80],
            "status": status if status in STATUSES else "unsupported",
            "evidence_id": str(item.get("evidence_id") or "")[:12],
            "quote": str(item.get("quote") or "")[:300],
            "correct_value": str(item.get("correct_value") or "")[:120],
            "note": str(item.get("note") or "")[:300],
        })
    return {"claims": claims, "summary": str(data.get("summary") or "")[:400]}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def enforce_quotes(audit: Dict[str, Any], outputs: List[str]) -> int:
    """verified / mismatch 的引用必须出现在原始输出里，否则降级为 unsupported；返回降级条数。"""
    haystack = "\n".join(_normalize(o) for o in outputs)
    downgraded = 0
    for claim in audit["claims"]:
        if claim["status"] == "unsupported":
            continue
        quote = _normalize(claim["quote"])
        if not quote or quote not in haystack:
            claim["note"] = f"{DOWNGRADE_NOTE}（原判定 {claim['status']}）；{claim['note']}".rstrip("；")
            claim["status"] = "unsupported"
            claim["downgraded"] = True
            downgraded += 1
    return downgraded


def count_claims(claims: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {status: sum(1 for c in claims if c["status"] == status) for status in STATUSES}
    return {"checked": len(claims), **counts}


def summary_line(counts: Dict[str, Any]) -> str:
    return (f"核对 {counts.get('checked', 0)} 条关键数字：✅ {counts.get('verified', 0)} 条一致，"
            f"❌ {counts.get('mismatch', 0)} 条与原始数据不符，⚠️ {counts.get('unsupported', 0)} 条找不到出处")


def render_markdown(audit: Dict[str, Any]) -> str:
    lines = ["# 数据审计", "", summary_line(audit["counts"])]
    if audit.get("summary"):
        lines += ["", audit["summary"]]
    for status, title in (("mismatch", "与原始数据不符"), ("unsupported", "找不到出处"), ("verified", "一致")):
        claims = [c for c in audit["claims"] if c["status"] == status]
        if not claims:
            continue
        lines += ["", f"## {title}（{len(claims)}）", ""]
        for claim in claims:
            head = f"- **{claim['role'] or '未知角色'}**：{claim['claim']}"
            if status == "mismatch" and claim["correct_value"]:
                head += f" → 原始数据为 **{claim['correct_value']}**"
            lines.append(head)
            if claim["quote"] and status != "unsupported":
                lines.append(f"  - 原文（{claim['evidence_id'] or '证据'}）：`{claim['quote']}`")
            if claim["note"]:
                lines.append(f"  - {claim['note']}")
    lines += ["", f"_由 {audit.get('model') or '审计模型'} 对照工具原始返回核对（{audit['version']}）。"
                  "LLM 审计，仅供参考；只标注、不改变评级。_"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------

def _audit_model(config: Any) -> str:
    from src.services.tradingagents_eval import JUDGE_MODEL_ENV

    return (os.environ.get(JUDGE_MODEL_ENV) or getattr(config, "litellm_model", "") or "").strip()


def run_audit(config: Any, report_dir: Path, calls: List[Dict[str, Any]], *, ticker: str,
              trade_date: str) -> Optional[Dict[str, int]]:
    """跑一次审计并写出结果；未启用、没有工具输出或模型输出无法解析时返回 None。"""
    if not audit_enabled():
        return None
    if not calls:
        logger.info("[TradingAgents/audit] no tool outputs recorded for %s; audit skipped", ticker)
        return None
    user = audit_input(report_dir, calls, ticker, trade_date)
    if user is None:
        logger.info("[TradingAgents/audit] no report text to audit for %s", ticker)
        return None
    from src.services.tradingagents_eval import llm_complete

    started = time.monotonic()
    audit = parse_audit_output(llm_complete(config, AUDIT_PROMPT, user))
    if audit is None:
        logger.warning("[TradingAgents/audit] unparseable audit output for %s; nothing written", ticker)
        return None
    downgraded = enforce_quotes(audit, [c.get("output") or "" for c in calls])
    counts = count_claims(audit["claims"])
    audit.update(version=AUDIT_VERSION, model=_audit_model(config), counts=counts, downgraded=downgraded,
                 elapsed_s=round(time.monotonic() - started, 1), input_chars=len(user))
    ref_dir = report_dir / "0_reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / AUDIT_JSON_FILE).write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    (report_dir / AUDIT_MD_FILE).write_text(render_markdown(audit), encoding="utf-8")
    logger.info("[TradingAgents/audit] %s: %s (downgraded %d, %.0fs, %d input chars)",
                ticker, counts, downgraded, audit["elapsed_s"], len(user))
    return counts


def read_audit(report_dir: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads((report_dir / AUDIT_JSON_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("counts"), dict) else None
