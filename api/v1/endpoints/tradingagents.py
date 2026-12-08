# -*- coding: utf-8 -*-
"""TradingAgents 多智能体深度研究 API。

一次研究约 20-40 次 LLM 调用、耗时数分钟，因此只提供后台任务接口；
为控制内存，同一时间只运行一个研究，其余按提交顺序排队（与固定观察池共用一条队列）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api.deps import get_config_dep
from api.v1.errors import api_error
from src.config import Config
from src.services.task_queue import TaskStatus as QueueTaskStatus
from src.services.task_queue import get_task_queue
from src.services.tradingagents_service import (
    TradingAgentsError,
    TradingAgentsService,
    apply_deep_model,
    list_reports,
    read_report,
    report_html_path,
)
from src.services.tradingagents_tasks import (
    MAX_QUEUED,
    TASK_REPORT_TYPE,
    TradingAgentsQueueError,
    active_task_id,
    cancel_research,
    list_research_tasks,
    queue_position,
    submit_research,
)

router = APIRouter()


class TradingAgentsTaskRequest(BaseModel):
    stock_code: str = Field(
        ..., min_length=1, max_length=400,
        description=f"股票代码；多个用逗号分隔（最多 {MAX_QUEUED} 个），每个代码排一个研究任务",
    )
    trade_date: Optional[str] = Field(None, description="YYYY-MM-DD，默认今天")
    analysts: Optional[List[str]] = Field(None, description="market/social/news/fundamentals 子集，默认取配置")
    polymarket_topics: Optional[List[str]] = Field(
        None, description="额外的 Polymarket 参考主题（最多 5 个），如 ['Anthropic IPO']，与默认主题合并"
    )
    use_default_polymarket: bool = Field(True, description="是否自动加入默认 Polymarket 参考主题与本股市场")
    deep_model: Optional[str] = Field(
        None, max_length=128,
        description="研究经理/组合经理用的模型，取自 /status 的 deep_model_options[].id；默认用服务端配置",
    )


class TradingAgentsQueuedTask(BaseModel):
    task_id: str
    trace_id: str
    status: str = "pending"
    message: str
    stock_code: str
    position: Optional[int] = Field(None, description="排在前面的任务数（含正在运行的）")


class TradingAgentsTaskAccepted(TradingAgentsQueuedTask):
    """第一个任务的字段平铺在顶层（兼容只提交一只的调用方），全部任务在 ``tasks``。"""

    tasks: List[TradingAgentsQueuedTask] = Field(default_factory=list)


class TradingAgentsTaskStatus(BaseModel):
    task_id: str
    trace_id: Optional[str] = None
    status: str
    progress: int = 0
    message: Optional[str] = None
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None


def _to_http_error(exc: TradingAgentsError) -> HTTPException:
    return api_error(exc.status_code, exc.code, exc.message)


def _status_value(status: Any) -> str:
    return status.value if isinstance(status, QueueTaskStatus) else str(status)


@router.get("/status")
def tradingagents_status(config: Config = Depends(get_config_dep)) -> Dict[str, Any]:
    return TradingAgentsService(config).status()


def _split_codes(raw: str) -> List[str]:
    codes: List[str] = []
    for item in raw.replace("，", ",").replace("\n", ",").split(","):
        code = item.strip().upper()
        if code and code not in codes:
            codes.append(code)
    return codes


def _queued(task: Any) -> TradingAgentsQueuedTask:
    return TradingAgentsQueuedTask(
        task_id=task.task_id,
        trace_id=task.trace_id or task.task_id,
        status=_status_value(task.status),
        message=task.message or "TradingAgents 研究任务已加入队列",
        stock_code=task.stock_code,
        position=queue_position(task.task_id),
    )


def _queue_error(exc: TradingAgentsQueueError) -> HTTPException:
    return api_error(409, exc.code, exc.message, detail={"task_id": exc.task_id} if exc.task_id else None)


@router.post("/tasks", status_code=202, response_model=TradingAgentsTaskAccepted)
def tradingagents_start_task(
    request: TradingAgentsTaskRequest,
    config: Config = Depends(get_config_dep),
) -> TradingAgentsTaskAccepted:
    codes = _split_codes(request.stock_code)
    if not codes or len(codes) > MAX_QUEUED or any(len(code) > 32 for code in codes):
        raise api_error(400, "tradingagents_invalid_codes", f"请提供 1-{MAX_QUEUED} 个股票代码，用逗号分隔")
    service = TradingAgentsService(config)
    try:
        service.ensure_ready()
        # 提交前先校验模型选择，不要等后台任务跑起来才失败
        apply_deep_model({}, request.deep_model)
    except TradingAgentsError as exc:
        raise _to_http_error(exc) from exc

    # 研究队列（与固定观察池共用）：同一时间只跑一个，其余按顺序排队
    accepted: List[TradingAgentsQueuedTask] = []
    for code in codes:
        try:
            task = submit_research(
                service,
                code,
                trade_date=request.trade_date,
                analysts=request.analysts,
                polymarket_topics=request.polymarket_topics,
                use_default_polymarket=request.use_default_polymarket,
                deep_model=request.deep_model,
            )
        except TradingAgentsQueueError as exc:
            if not accepted:
                raise _queue_error(exc) from exc
            # 部分已入队：保留已入队的，其余在返回里说明
            break
        accepted.append(_queued(task))
    first = accepted[0]
    message = first.message
    if len(accepted) < len(codes):
        message = f"已加入 {len(accepted)} 个，其余因重复或队列已满未加入"
    elif len(accepted) > 1:
        message = f"已加入 {len(accepted)} 个研究任务"
    return TradingAgentsTaskAccepted(**{**first.model_dump(), "message": message}, tasks=accepted)


@router.get("/tasks")
def tradingagents_list_tasks() -> Dict[str, Any]:
    """研究队列：运行中与排队中的任务（按顺序），以及最近结束的任务。"""
    listed = list_research_tasks()

    def item(task: Any) -> Dict[str, Any]:
        result = task.result if isinstance(task.result, dict) else {}
        return {
            "task_id": task.task_id,
            "stock_code": task.stock_code,
            "status": _status_value(task.status),
            "message": task.message,
            "error": task.error,
            "created_at": task.created_at.isoformat() if task.created_at else None,
            "started_at": task.started_at.isoformat() if task.started_at else None,
            "completed_at": task.completed_at.isoformat() if task.completed_at else None,
            "rating": result.get("rating"),
            "report_id": result.get("report_id"),
        }

    return {"queue": [item(t) for t in listed["queue"]], "recent": [item(t) for t in listed["recent"]],
            "max_queued": MAX_QUEUED}


@router.delete("/tasks/{task_id}", response_model=TradingAgentsTaskStatus)
def tradingagents_cancel_task(task_id: str) -> TradingAgentsTaskStatus:
    try:
        task = cancel_research(task_id)
    except TradingAgentsQueueError as exc:
        raise _queue_error(exc) from exc
    return TradingAgentsTaskStatus(task_id=task.task_id, trace_id=task.trace_id or task.task_id,
                                   status=_status_value(task.status), progress=task.progress, message=task.message)


@router.get("/tasks/{task_id}", response_model=TradingAgentsTaskStatus)
def tradingagents_task_status(task_id: str) -> TradingAgentsTaskStatus:
    task = get_task_queue().get_task(task_id)
    if task is None or task.report_type != TASK_REPORT_TYPE:
        raise api_error(404, "tradingagents_task_not_found", f"TradingAgents 任务 {task_id} 不存在或已过期")

    result = task.result if task.status == QueueTaskStatus.COMPLETED and isinstance(task.result, dict) else None
    return TradingAgentsTaskStatus(
        task_id=task.task_id,
        trace_id=task.trace_id or task.task_id,
        status=_status_value(task.status),
        progress=task.progress,
        message=task.message,
        error=task.error,
        result=result,
    )


@router.get("/running")
def tradingagents_running_task() -> Dict[str, Optional[str]]:
    return {"task_id": active_task_id()}


@router.get("/scorecard")
def tradingagents_scorecard(
    source: str = Query("all", pattern="^(all|manual|pool)$"),
) -> Dict[str, Any]:
    """研究成绩单：只读评估状态，不触发重算（评估循环每 6 小时跑一次）。"""
    from src.services.tradingagents_eval import load_scorecard

    return load_scorecard(source)


@router.get("/reports")
def tradingagents_reports(
    limit: int = Query(50, ge=1, le=200),
    config: Config = Depends(get_config_dep),
) -> Dict[str, Any]:
    return {"reports": list_reports(config, limit=limit)}


@router.get("/reports/{report_id}")
def tradingagents_report_detail(report_id: str, config: Config = Depends(get_config_dep)) -> Dict[str, Any]:
    try:
        return read_report(config, report_id)
    except TradingAgentsError as exc:
        raise _to_http_error(exc) from exc


@router.get("/reports/{report_id}/html")
def tradingagents_report_html(report_id: str) -> FileResponse:
    try:
        path = report_html_path(report_id)
    except TradingAgentsError as exc:
        raise _to_http_error(exc) from exc
    return FileResponse(path, media_type="text/html; charset=utf-8")
