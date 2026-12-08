# -*- coding: utf-8 -*-
"""TradingAgents 研究任务队列：按提交顺序一只一只跑。

一次研究占用数百 MB 内存，同一时间只能跑一个；网页提交和固定观察池共用这条队列：
任务提交后立即返回（pending，排队），由专用的单线程执行器顺序执行。任务状态仍记在通用后台任务队列里，
``GET /tasks/{id}`` 和 SSE 事件不变。研究要跑几分钟，不占用通用分析线程池（它和每日分析共用）。

- 同一只股票、同一研究日已在排队或运行时拒绝重复提交；排队上限 ``MAX_QUEUED``。
- 只能取消还没开始的任务；已经开始的研究无法中断。
- 队列只在内存里，服务重启后排队中的任务会丢失。
"""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from src.services.task_queue import TaskInfo
from src.services.task_queue import TaskStatus as QueueTaskStatus
from src.services.task_queue import get_task_queue

TASK_REPORT_TYPE = "tradingagents"
MAX_QUEUED = 10
RECENT_FINISHED = 10

_lock = threading.Lock()
_executor: Optional[ThreadPoolExecutor] = None
# 排队中 + 运行中的任务，按提交顺序
_queue: List[str] = []
_running_task_id: Optional[str] = None
_futures: Dict[str, Future] = {}
_keys: Dict[str, str] = {}          # task_id -> "TICKER|研究日"
_finished: List[str] = []           # 最近结束的任务（新的在后）


class TradingAgentsQueueError(Exception):
    def __init__(self, code: str, message: str, task_id: Optional[str] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.task_id = task_id


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tradingagents")
    return _executor


def _dedupe_key(stock_code: str, trade_date: Optional[str]) -> str:
    return f"{(stock_code or '').strip().upper()}|{trade_date or date.today().isoformat()}"


def _forget(task_id: str) -> None:
    if task_id in _queue:
        _queue.remove(task_id)
    _futures.pop(task_id, None)
    _keys.pop(task_id, None)
    _finished.append(task_id)
    del _finished[:-RECENT_FINISHED]


def _prune_stale() -> None:
    """通用任务队列已经清理掉、或已结束的任务移出队列（服务异常时的兜底）。"""
    queue = get_task_queue()
    for task_id in list(_queue):
        task = queue.get_task(task_id)
        if task is None or task.status not in (QueueTaskStatus.PENDING, QueueTaskStatus.PROCESSING):
            _forget(task_id)


def active_task_id() -> Optional[str]:
    """正在运行的研究任务 id；没有任务在跑时返回 None。"""
    with _lock:
        task_id = _running_task_id
    if not task_id:
        return None
    task = get_task_queue().get_task(task_id)
    if task is None or task.status != QueueTaskStatus.PROCESSING:
        return None
    return task_id


def queue_position(task_id: str) -> Optional[int]:
    """排在它前面的任务数（含正在运行的）；不在队列里时为 None。"""
    with _lock:
        return _queue.index(task_id) if task_id in _queue else None


def submit_research(service: Any, stock_code: str, **analyze_kwargs: Any) -> TaskInfo:
    """把 ``service.analyze(stock_code, **analyze_kwargs)`` 加入研究队列，立即返回（pending）。"""
    task_id = uuid.uuid4().hex
    task_queue = get_task_queue()
    key = _dedupe_key(stock_code, analyze_kwargs.get("trade_date"))

    def run_research() -> Dict[str, Any]:
        global _running_task_id
        with _lock:
            _running_task_id = task_id
        try:
            task_queue.update_task_progress(task_id, 10, "TradingAgents 多智能体研究进行中，通常需要 7-10 分钟")
            return service.analyze(stock_code, **analyze_kwargs)
        finally:
            with _lock:
                if _running_task_id == task_id:
                    _running_task_id = None
                _forget(task_id)

    with _lock:
        _prune_stale()
        duplicate = next((tid for tid, k in _keys.items() if k == key), None)
        if duplicate:
            raise TradingAgentsQueueError(
                "tradingagents_duplicate", f"{stock_code} 当天的研究已在队列中", duplicate)
        if len(_queue) >= MAX_QUEUED:
            raise TradingAgentsQueueError(
                "tradingagents_queue_full", f"研究队列已满（最多 {MAX_QUEUED} 个），请等前面的完成后再添加")
        ahead = len(_queue)
        _queue.append(task_id)
        _keys[task_id] = key
        try:
            task = task_queue.submit_background_task(
                run_research,
                stock_code=stock_code,
                stock_name=stock_code,
                report_type=TASK_REPORT_TYPE,
                message=f"排队中，前面还有 {ahead} 个" if ahead else "即将开始",
                task_id=task_id,
                trace_id=task_id,
                executor=_get_executor(),
            )
        except Exception:
            _queue.remove(task_id)
            _keys.pop(task_id, None)
            raise
        future = task_queue._futures.get(task_id)  # noqa: SLF001 - 取消排队任务需要 Future
        if future is not None:
            _futures[task_id] = future
    return task


def cancel_research(task_id: str) -> TaskInfo:
    """取消还没开始的研究任务。"""
    task_queue = get_task_queue()
    with _lock:
        if task_id not in _queue:
            raise TradingAgentsQueueError("tradingagents_task_not_queued", "任务不在研究队列中", task_id)
        future = _futures.get(task_id)
        if task_id == _running_task_id or future is None or not future.cancel():
            raise TradingAgentsQueueError("tradingagents_task_running", "研究已经开始，无法取消", task_id)
        _forget(task_id)
    with task_queue._data_lock:  # noqa: SLF001 - 与通用队列内部状态保持一致
        task = task_queue._tasks.get(task_id)  # noqa: SLF001
        if task is not None:
            task.status = QueueTaskStatus.CANCELLED
            task.completed_at = datetime.now()
            task.message = "已取消"
    task_queue._broadcast_event("task_cancelled", {"task_id": task_id})  # noqa: SLF001
    return task_queue.get_task(task_id) or task


def list_research_tasks() -> Dict[str, List[TaskInfo]]:
    """队列（运行中 + 排队中，按顺序）和最近结束的任务（新的在前）。"""
    task_queue = get_task_queue()
    with _lock:
        _prune_stale()
        queued, finished = list(_queue), list(reversed(_finished))
    active = [t for t in (task_queue.get_task(tid) for tid in queued) if t is not None]
    recent = [t for t in (task_queue.get_task(tid) for tid in finished) if t is not None]
    return {"queue": active, "recent": recent}
