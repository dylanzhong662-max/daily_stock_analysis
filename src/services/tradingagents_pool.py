# -*- coding: utf-8 -*-
"""TradingAgents 固定观察池：每周对同一批股票自动做一次深度研究。

手动发起的研究只覆盖"想到才跑"的股票，样本有挑选偏差；固定观察池每周给同一批股票各出一个评级，
成绩单可以只看这部分样本（``source=pool``）。

- ``TRADINGAGENTS_WATCH_POOL``：逗号分隔的代码，空表示关闭。
- ``TRADINGAGENTS_WATCH_POOL_SCHEDULE``：``<星期> HH:MM``，默认 ``saturday 10:00``（容器本地时区），
  此时研究基于美股周五收盘。

调度：后台任务每 10 分钟检查一次，当前时间过了本周的触发点、且这一轮还没跑完就开始跑；
按顺序一只一只加入与网页共用的研究队列（排在网页已提交的任务后面），等它跑完再加下一只。进度记在
``data/tradingagents/pool_state.json``，进程重启后从没跑的那只继续；某只失败只记日志，不在本轮重试。
首次启用时把最近一个触发点记为已完成，不会一上线就补跑上一周。研究结果不推送，只进成绩单。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

POOL_ENV = "TRADINGAGENTS_WATCH_POOL"
SCHEDULE_ENV = "TRADINGAGENTS_WATCH_POOL_SCHEDULE"
DEFAULT_SCHEDULE = "saturday 10:00"
POOL_SOURCE = "pool"
POOL_TASK_NAME = "tradingagents_watch_pool"
CHECK_INTERVAL_SECONDS = 10 * 60
_POLL_SECONDS = 30
# 队列满时最多等多久再加入；本只研究的等待上限 = 基础时长 + 前面每个任务一份；超时就留到下次检查
_WAIT_FREE_SECONDS = 2 * 60 * 60
_WAIT_DONE_SECONDS = 60 * 60
_WAIT_PER_TASK_AHEAD = 15 * 60
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

_pool_lock = threading.Lock()


def parse_pool(raw: Optional[str]) -> List[str]:
    seen: List[str] = []
    for item in (raw or "").replace("，", ",").split(","):
        code = item.strip().upper()
        if code and code not in seen:
            seen.append(code)
    return seen


def parse_schedule(raw: Optional[str]) -> Tuple[int, int, int]:
    """``"saturday 10:00"`` → (5, 10, 0)；格式不对抛 ValueError。"""
    text = (raw or DEFAULT_SCHEDULE).strip().lower()
    try:
        day, clock = text.split()
        hour, minute = (int(part) for part in clock.split(":"))
        weekday = _WEEKDAYS.index(day)
    except ValueError as exc:
        raise ValueError(f"{SCHEDULE_ENV} 应为 '<星期> HH:MM'，如 'saturday 10:00'，收到: {raw!r}") from exc
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise ValueError(f"{SCHEDULE_ENV} 时间超出范围: {raw!r}")
    return weekday, hour, minute


def latest_slot(now: datetime, weekday: int, hour: int, minute: int) -> datetime:
    """不晚于 ``now`` 的最近一个触发点。"""
    slot = (now - timedelta(days=(now.weekday() - weekday) % 7)).replace(
        hour=hour, minute=minute, second=0, microsecond=0)
    return slot if slot <= now else slot - timedelta(days=7)


def state_path() -> Path:
    from src.services.tradingagents_service import TRADINGAGENTS_DATA_DIR

    return TRADINGAGENTS_DATA_DIR / "pool_state.json"


def _load_state(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _save_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _research_one(service: Any, code: str, *, sleep: Callable[[float], None]) -> str:
    """加入研究队列并等它结束；返回 completed / failed / timeout。"""
    from src.services.task_queue import TaskStatus, get_task_queue
    from src.services.tradingagents_tasks import TradingAgentsQueueError, queue_position, submit_research

    waited = 0.0
    while True:
        try:
            task_id = submit_research(service, code, source=POOL_SOURCE).task_id
            break
        except TradingAgentsQueueError as exc:
            if exc.code == "tradingagents_duplicate" and exc.task_id:
                # 网页已经提交了同一只、同一天的研究：等那一个，不重复跑
                task_id = exc.task_id
                break
            if waited >= _WAIT_FREE_SECONDS:
                return "timeout"
            sleep(_POLL_SECONDS)
            waited += _POLL_SECONDS
    waited = 0.0
    limit = _WAIT_DONE_SECONDS + (queue_position(task_id) or 0) * _WAIT_PER_TASK_AHEAD
    while waited < limit:
        info = get_task_queue().get_task(task_id)
        if info is None:
            return "failed"
        if info.status == TaskStatus.COMPLETED:
            return "completed"
        if info.status not in (TaskStatus.PENDING, TaskStatus.PROCESSING):
            logger.warning("[TradingAgents/pool] %s %s: %s", code, info.status, info.error)
            return "failed"
        sleep(_POLL_SECONDS)
        waited += _POLL_SECONDS
    return "timeout"


def run_pool_once(config: Any = None, *, now: Optional[datetime] = None,
                  research: Optional[Callable[[str], str]] = None,
                  path: Optional[Path] = None) -> Dict[str, Any]:
    """检查一次：到点且本轮没跑完就继续跑。``research`` 供测试替换。"""
    pool = parse_pool(os.environ.get(POOL_ENV))
    if not pool:
        return {"status": "disabled"}
    if not _pool_lock.acquire(blocking=False):  # 上一次检查还在跑
        return {"status": "running"}
    try:
        slot = latest_slot(now or datetime.now(), *parse_schedule(os.environ.get(SCHEDULE_ENV))).isoformat()
        path = path or state_path()
        state = _load_state(path)
        if state is None:
            _save_state(path, {"completed_slot": slot})
            logger.info("[TradingAgents/pool] enabled; first run after %s", slot)
            return {"status": "initialized", "slot": slot}
        # ISO 时间串可直接比较；改了触发时间后，不早于已完成轮次的触发点都不补跑
        if (state.get("completed_slot") or "") >= slot:
            return {"status": "done", "slot": slot}
        if state.get("slot") != slot:
            state = {"completed_slot": state.get("completed_slot"), "slot": slot, "results": {}}

        if research is None:
            from src.config import get_config
            from src.services.tradingagents_service import TradingAgentsService

            service = TradingAgentsService(config or get_config())
            service.ensure_ready()
            research = lambda code: _research_one(service, code, sleep=time.sleep)  # noqa: E731

        results: Dict[str, str] = state.setdefault("results", {})
        for code in pool:
            if code in results:
                continue
            logger.info("[TradingAgents/pool] researching %s for slot %s", code, slot)
            try:
                outcome = research(code)
            except Exception as exc:  # 单只失败不影响其他
                logger.warning("[TradingAgents/pool] %s failed: %s", code, exc)
                outcome = "failed"
            if outcome == "timeout":  # 护栏一直被占或研究卡住：这一只留到下次检查
                _save_state(path, state)
                return {"status": "paused", "slot": slot, "results": results}
            results[code] = outcome
            _save_state(path, state)
        state["completed_slot"] = slot
        _save_state(path, state)
        logger.info("[TradingAgents/pool] slot %s done: %s", slot, results)
        return {"status": "completed", "slot": slot, "results": results}
    finally:
        _pool_lock.release()


def build_pool_background_tasks(config: Any) -> List[Dict[str, Any]]:
    """配置了观察池且 TradingAgents 已启用时注册检查任务。"""
    if not getattr(config, "tradingagents_enabled", False) or not parse_pool(os.environ.get(POOL_ENV)):
        return []
    try:
        parse_schedule(os.environ.get(SCHEDULE_ENV))
    except ValueError as exc:
        logger.error("[TradingAgents/pool] disabled: %s", exc)
        return []

    def task() -> None:
        result = run_pool_once()
        if result.get("status") not in ("done", "running"):
            logger.info("[TradingAgents/pool] %s", result)

    return [{
        "task": task,
        "interval_seconds": CHECK_INTERVAL_SECONDS,
        "run_immediately": True,
        "name": POOL_TASK_NAME,
    }]
