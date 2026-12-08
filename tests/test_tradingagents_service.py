# -*- coding: utf-8 -*-
"""Tests for the optional TradingAgents deep-research integration."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import litellm  # noqa: F401
except ModuleNotFoundError:
    sys.modules["litellm"] = MagicMock()

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.v1.endpoints import tradingagents as ta_endpoint
from src.services import tradingagents_tasks as ta_tasks
from src.services import tradingagents_service as svc
from src.services.tradingagents_service import (
    TradingAgentsError,
    TradingAgentsService,
    apply_deep_model,
    build_tradingagents_config,
    deep_model_options,
    rating_to_operation_advice,
    resolve_llm_route,
    to_yfinance_ticker,
)

_TA_ENV_KEYS = [
    "TRADINGAGENTS_LLM_PROVIDER",
    "TRADINGAGENTS_DEEP_THINK_LLM",
    "TRADINGAGENTS_QUICK_THINK_LLM",
    "TRADINGAGENTS_LLM_BACKEND_URL",
    "TRADINGAGENTS_OUTPUT_LANGUAGE",
    "TRADINGAGENTS_RESULTS_DIR",
    "TRADINGAGENTS_CACHE_DIR",
    "TRADINGAGENTS_MEMORY_LOG_PATH",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENAI_COMPATIBLE_API_KEY",
    "FMP_API_KEY",
    "TRADINGAGENTS_DATA_SOURCE",
    "TRADINGAGENTS_DEEP_THINK_PROXY",
    "TRADINGAGENTS_QUICK_THINK_PROXY",
    "TRADINGAGENTS_DEEP_THINK_PROVIDER",
    "TRADINGAGENTS_DEEP_MODEL_OPTIONS",
]


def _clean_env():
    env = {k: v for k, v in os.environ.items() if k not in _TA_ENV_KEYS}
    return patch.dict(os.environ, env, clear=True)


def _config(**overrides):
    base = dict(
        litellm_model="",
        llm_model_list=[],
        report_language="zh",
        gemini_api_keys=[],
        anthropic_api_keys=[],
        deepseek_api_keys=[],
        openai_api_keys=[],
        openai_base_url=None,
        tradingagents_enabled=True,
        tradingagents_analysts=["market", "news"],
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _default_ta_config():
    return {
        "results_dir": "~/.tradingagents/logs",
        "data_cache_dir": "~/.tradingagents/cache",
        "memory_log_path": "~/.tradingagents/memory/trading_memory.md",
        "llm_provider": "openai",
        "deep_think_llm": "gpt-6-sol",
        "quick_think_llm": "gpt-6-luna",
        "backend_url": None,
        "output_language": "English",
    }


def _skip_gpt_structured_output():
    """假 tradingagents 包里没有 llm_clients；这个补丁不吞异常，analyze 测试里跳过它（不留全局安装状态）。"""
    return patch("src.services.tradingagents_proxy.install_gpt_structured_output")


def _fake_tradingagents_modules(graph_cls):
    pkg = types.ModuleType("tradingagents")
    pkg.__version__ = "0.6.0"
    graph_module = types.ModuleType("tradingagents.graph.trading_graph")
    graph_module.TradingAgentsGraph = graph_cls
    config_module = types.ModuleType("tradingagents.default_config")
    config_module.build_default_config = _default_ta_config
    return {
        "tradingagents": pkg,
        "tradingagents.graph": types.ModuleType("tradingagents.graph"),
        "tradingagents.graph.trading_graph": graph_module,
        "tradingagents.default_config": config_module,
    }


class TickerConversionTest(unittest.TestCase):
    def test_converts_dsa_codes_to_yahoo(self):
        self.assertEqual(to_yfinance_ticker("600519"), "600519.SS")
        self.assertEqual(to_yfinance_ticker("000001"), "000001.SZ")
        self.assertEqual(to_yfinance_ticker("hk00700"), "0700.HK")
        self.assertEqual(to_yfinance_ticker("aapl"), "AAPL")

    def test_empty_code_rejected(self):
        with self.assertRaises(TradingAgentsError) as ctx:
            to_yfinance_ticker("  ")
        self.assertEqual(ctx.exception.code, "tradingagents_invalid_code")


class LlmRouteTest(unittest.TestCase):
    def test_gemini_maps_to_google(self):
        route = resolve_llm_route(_config(litellm_model="gemini/gemini-3-pro", gemini_api_keys=["g" * 20]))
        self.assertEqual(route["provider"], "google")
        self.assertEqual(route["model"], "gemini-3-pro")
        self.assertEqual(route["api_key"], "g" * 20)

    def test_anthropic_and_deepseek(self):
        self.assertEqual(resolve_llm_route(_config(litellm_model="anthropic/claude-sonnet-5"))["provider"], "anthropic")
        self.assertEqual(resolve_llm_route(_config(litellm_model="deepseek/deepseek-chat"))["provider"], "deepseek")

    def test_openai_with_base_url(self):
        route = resolve_llm_route(
            _config(
                litellm_model="openai/gpt-6-luna",
                openai_api_keys=["sk-" + "x" * 20],
                openai_base_url="https://relay.example.com/v1",
            )
        )
        self.assertEqual(route["provider"], "openai")
        self.assertEqual(route["backend_url"], "https://relay.example.com/v1")

    def test_channel_alias_resolves_through_model_list(self):
        config = _config(
            litellm_model="my-alias",
            llm_model_list=[
                {
                    "model_name": "my-alias",
                    "litellm_params": {
                        "model": "dashscope/qwen-max",
                        "api_key": "k" * 20,
                        "api_base": "https://dashscope.example.com/v1",
                    },
                }
            ],
        )
        route = resolve_llm_route(config)
        self.assertEqual(route["provider"], "openai_compatible")
        self.assertEqual(route["model"], "qwen-max")
        self.assertEqual(route["backend_url"], "https://dashscope.example.com/v1")

    def test_unknown_provider_without_base_url_rejected(self):
        with self.assertRaises(TradingAgentsError) as ctx:
            resolve_llm_route(_config(litellm_model="dashscope/qwen-max"))
        self.assertEqual(ctx.exception.code, "tradingagents_llm_unsupported")

    def test_missing_model_rejected(self):
        with self.assertRaises(TradingAgentsError) as ctx:
            resolve_llm_route(_config())
        self.assertEqual(ctx.exception.code, "tradingagents_llm_not_configured")


class BuildConfigTest(unittest.TestCase):
    def test_maps_dsa_model_and_isolates_paths(self):
        with _clean_env():
            cfg = build_tradingagents_config(
                _config(litellm_model="gemini/gemini-3-pro", gemini_api_keys=["g" * 20]),
                _default_ta_config,
            )
            self.assertEqual(os.environ.get("GOOGLE_API_KEY"), "g" * 20)
        self.assertEqual(cfg["llm_provider"], "google")
        self.assertEqual(cfg["deep_think_llm"], "gemini-3-pro")
        self.assertEqual(cfg["quick_think_llm"], "gemini-3-pro")
        self.assertEqual(cfg["output_language"], "Chinese")
        for key in ("results_dir", "data_cache_dir", "memory_log_path"):
            self.assertTrue(Path(cfg[key]).as_posix().startswith("data/tradingagents/"), cfg[key])

    def test_existing_api_key_env_not_overwritten(self):
        with _clean_env():
            os.environ["GOOGLE_API_KEY"] = "user-key"
            build_tradingagents_config(
                _config(litellm_model="gemini/gemini-3-pro", gemini_api_keys=["g" * 20]),
                _default_ta_config,
            )
            self.assertEqual(os.environ["GOOGLE_API_KEY"], "user-key")

    def test_tradingagents_env_overrides_take_priority(self):
        def defaults_with_env():
            cfg = _default_ta_config()
            cfg.update(deep_think_llm="claude-opus-5-5", results_dir="/custom/logs")
            return cfg

        with _clean_env():
            os.environ["TRADINGAGENTS_DEEP_THINK_LLM"] = "claude-opus-5-5"
            os.environ["TRADINGAGENTS_RESULTS_DIR"] = "/custom/logs"
            cfg = build_tradingagents_config(
                _config(litellm_model="anthropic/claude-sonnet-5"), defaults_with_env
            )
        self.assertEqual(cfg["deep_think_llm"], "claude-opus-5-5")
        self.assertEqual(cfg["quick_think_llm"], "claude-sonnet-5")
        self.assertEqual(cfg["results_dir"], "/custom/logs")

    def test_explicit_provider_skips_dsa_mapping(self):
        with _clean_env():
            os.environ["TRADINGAGENTS_LLM_PROVIDER"] = "openai"
            # 未配置 LITELLM_MODEL 也不应报错
            cfg = build_tradingagents_config(_config(), _default_ta_config)
        self.assertEqual(cfg["deep_think_llm"], "gpt-6-sol")


class RatingMappingTest(unittest.TestCase):
    def test_five_tier_ratings(self):
        expected = {"Buy": "买入", "Overweight": "加仓", "Hold": "持有", "Underweight": "减仓", "Sell": "卖出"}
        for rating, advice in expected.items():
            self.assertEqual(rating_to_operation_advice(rating, "zh"), advice)

    def test_review_maps_to_wait(self):
        self.assertEqual(rating_to_operation_advice("REVIEW", "zh"), "观望")

    def test_english_report_language(self):
        self.assertEqual(rating_to_operation_advice("Buy", "en"), "Buy")


class ServiceTest(unittest.TestCase):
    def test_disabled(self):
        with self.assertRaises(TradingAgentsError) as ctx:
            TradingAgentsService(_config(tradingagents_enabled=False)).ensure_ready()
        self.assertEqual(ctx.exception.code, "tradingagents_disabled")
        self.assertEqual(ctx.exception.status_code, 403)

    def test_not_installed(self):
        with patch.object(svc.importlib, "import_module", side_effect=ImportError("no module")):
            with self.assertRaises(TradingAgentsError) as ctx:
                TradingAgentsService(_config()).ensure_ready()
        self.assertEqual(ctx.exception.code, "tradingagents_not_installed")

    def test_status_reports_availability(self):
        with patch.object(svc.importlib, "import_module", side_effect=ImportError("no module")):
            status = TradingAgentsService(_config(tradingagents_enabled=False)).status()
        self.assertEqual(status["enabled"], False)
        self.assertEqual(status["available"], False)

    def test_invalid_analysts_and_dates(self):
        graph_cls = MagicMock()
        with patch.dict(sys.modules, _fake_tradingagents_modules(graph_cls)):
            service = TradingAgentsService(_config(litellm_model="anthropic/claude-sonnet-5"))
            with self.assertRaises(TradingAgentsError) as ctx:
                service.analyze("AAPL", analysts=["astrology"])
            self.assertEqual(ctx.exception.code, "tradingagents_invalid_analysts")
            future = (date.today() + timedelta(days=2)).isoformat()
            for bad_date in ("2026/01/01", future):
                with self.assertRaises(TradingAgentsError) as ctx:
                    service.analyze("AAPL", trade_date=bad_date)
                self.assertEqual(ctx.exception.code, "tradingagents_invalid_date")
        graph_cls.assert_not_called()

    def test_analyze_runs_graph_and_collects_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_md = Path(tmp) / "complete_report.md"
            report_md.write_text("# report", encoding="utf-8")
            report_md.with_suffix(".html").write_text("<html></html>", encoding="utf-8")

            graph = MagicMock()
            graph.propagate.return_value = (
                {
                    "market_report": "市场",
                    "news_report": "新闻",
                    "final_trade_decision": "**Rating**: Overweight",
                },
                "Overweight",
            )
            graph.save_reports.return_value = report_md
            graph_cls = MagicMock(return_value=graph)

            with _clean_env(), patch.dict(sys.modules, _fake_tradingagents_modules(graph_cls)), \
                    _skip_gpt_structured_output():
                service = TradingAgentsService(_config(litellm_model="anthropic/claude-sonnet-5"))
                result = service.analyze("hk00700", trade_date="2026-09-01")

        graph_cls.assert_called_once()
        self.assertEqual(graph_cls.call_args.kwargs["selected_analysts"], ("market", "news"))
        self.assertEqual(graph_cls.call_args.kwargs["config"]["llm_provider"], "anthropic")
        graph.propagate.assert_called_once_with("0700.HK", "2026-09-01")
        self.assertEqual(result["rating"], "Overweight")
        self.assertEqual(result["operation_advice"], "加仓")
        self.assertEqual(result["ticker"], "0700.HK")
        self.assertEqual(result["market_report"], "市场")
        self.assertEqual(result["sentiment_report"], "")
        self.assertTrue(result["report_html_path"].endswith("complete_report.html"))
        self.assertIn("Overweight", svc.format_notification(result))
        self.assertIsNone(result["audit"])  # 未启用审计
        self.assertNotIn("数据审计", svc.format_notification(result))

    def _analyze_with_audit(self, run_audit):
        with tempfile.TemporaryDirectory() as tmp:
            report_md = Path(tmp) / "complete_report.md"
            report_md.write_text("# report", encoding="utf-8")
            graph = MagicMock()
            graph.propagate.return_value = ({"final_trade_decision": "**Rating**: Hold"}, "Hold")
            graph.save_reports.return_value = report_md
            with _clean_env(), patch.dict(sys.modules, _fake_tradingagents_modules(MagicMock(return_value=graph))), \
                    patch("src.services.tradingagents_audit.run_audit", run_audit), _skip_gpt_structured_output():
                return TradingAgentsService(_config(litellm_model="anthropic/claude-sonnet-5")).analyze(
                    "AAPL", trade_date="2026-09-01")

    def test_audit_failure_does_not_fail_research(self):
        result = self._analyze_with_audit(MagicMock(side_effect=RuntimeError("judge down")))
        self.assertEqual(result["rating"], "Hold")
        self.assertIsNone(result["audit"])

    def test_audit_counts_in_result_and_notification(self):
        counts = {"checked": 6, "verified": 3, "mismatch": 2, "unsupported": 1}
        run_audit = MagicMock(return_value=counts)
        result = self._analyze_with_audit(run_audit)
        self.assertEqual(result["audit"], counts)
        self.assertEqual(run_audit.call_args.kwargs, {"ticker": "AAPL", "trade_date": "2026-09-01"})
        text = svc.format_notification(result)
        self.assertIn("**数据审计**：⚠️ 核对 6 条关键数字", text)
        self.assertIn("❌ 2 条与原始数据不符", text)


class EndpointTest(unittest.TestCase):
    def _client(self, config):
        app = FastAPI()
        app.include_router(ta_endpoint.router, prefix="/api/v1/tradingagents")
        app.dependency_overrides[ta_endpoint.get_config_dep] = lambda: config
        return TestClient(app)

    def test_start_task_rejected_when_disabled(self):
        response = self._client(_config(tradingagents_enabled=False)).post(
            "/api/v1/tradingagents/tasks", json={"stock_code": "AAPL"}
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["detail"]["error"], "tradingagents_disabled")

    def test_start_task_submits_background_job(self):
        queue = MagicMock()
        queue.submit_background_task.return_value = SimpleNamespace(
            task_id="t1", trace_id="t1", status="pending", message="TradingAgents 研究任务已提交", stock_code="AAPL"
        )
        queue._futures = {}
        with (
            patch.object(ta_endpoint.TradingAgentsService, "ensure_ready", return_value=None),
            patch.object(ta_tasks, "get_task_queue", return_value=queue),
            patch.object(ta_tasks, "_queue", []),
            patch.object(ta_tasks, "_keys", {}),
        ):
            response = self._client(_config()).post(
                "/api/v1/tradingagents/tasks", json={"stock_code": "AAPL", "analysts": ["market"]}
            )
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["task_id"], "t1")
        self.assertEqual([t["task_id"] for t in response.json()["tasks"]], ["t1"])
        kwargs = queue.submit_background_task.call_args.kwargs
        self.assertEqual(kwargs["report_type"], "tradingagents")
        self.assertEqual(kwargs["stock_code"], "AAPL")

    def test_start_task_rejects_unknown_model(self):
        with _clean_env(), patch.object(ta_endpoint.TradingAgentsService, "ensure_ready", return_value=None):
            response = self._client(_config()).post(
                "/api/v1/tradingagents/tasks", json={"stock_code": "AAPL", "deep_model": "openai:gpt-4o"}
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"]["error"], "tradingagents_invalid_model")

    def test_task_status_not_found_for_other_report_type(self):
        queue = MagicMock()
        queue.get_task.return_value = SimpleNamespace(report_type="screening_screen")
        with patch.object(ta_endpoint, "get_task_queue", return_value=queue):
            response = self._client(_config()).get("/api/v1/tradingagents/tasks/abc")
        self.assertEqual(response.status_code, 404)


class DeepModelOptionsTest(unittest.TestCase):
    _OPTIONS = "openai_compatible:gpt-6.1-sol@proxy, deepseek:deepseek-v4-pro ,bad,deepseek:"

    def test_parse_whitelist(self):
        with _clean_env(), patch.dict(os.environ, {"TRADINGAGENTS_DEEP_MODEL_OPTIONS": self._OPTIONS}):
            options = deep_model_options()
        self.assertEqual([o["id"] for o in options], ["openai_compatible:gpt-6.1-sol", "deepseek:deepseek-v4-pro"])
        self.assertTrue(options[0]["proxied"])
        self.assertFalse(options[1]["proxied"])
        self.assertIn("aihubmix", options[0]["label"])

    def test_apply_switches_provider_and_proxy(self):
        env = {"TRADINGAGENTS_DEEP_MODEL_OPTIONS": self._OPTIONS,
               "TRADINGAGENTS_DEEP_THINK_PROXY": "http://proxy:8118"}
        with _clean_env(), patch.dict(os.environ, env):
            gpt = apply_deep_model({"deep_think_backend_url": "https://aihubmix.com/v1"},
                                   "openai_compatible:gpt-6.1-sol")
            ds = apply_deep_model({"deep_think_backend_url": "https://aihubmix.com/v1"}, "deepseek:deepseek-v4-pro")
            untouched = apply_deep_model({"deep_think_llm": "x"}, None)
            with self.assertRaises(TradingAgentsError):
                apply_deep_model({}, "openai:gpt-4o")
        self.assertEqual((gpt["deep_think_provider"], gpt["deep_think_llm"]), ("openai_compatible", "gpt-6.1-sol"))
        self.assertEqual(gpt["deep_think_proxy"], "http://proxy:8118")
        self.assertEqual(gpt["deep_think_backend_url"], "https://aihubmix.com/v1")
        self.assertEqual((ds["deep_think_provider"], ds["deep_think_llm"]), ("deepseek", "deepseek-v4-pro"))
        self.assertIsNone(ds["deep_think_proxy"])
        self.assertIsNone(ds["deep_think_backend_url"])
        self.assertEqual(untouched, {"deep_think_llm": "x"})

    def test_status_lists_options_and_default(self):
        env = {"TRADINGAGENTS_DEEP_MODEL_OPTIONS": self._OPTIONS, "TRADINGAGENTS_DEEP_THINK_LLM": "gpt-6.1-sol",
               "TRADINGAGENTS_DEEP_THINK_PROVIDER": "openai_compatible"}
        with _clean_env(), patch.dict(os.environ, env):
            status = TradingAgentsService(_config()).status()
        self.assertEqual(status["deep_model_default"], "openai_compatible:gpt-6.1-sol")
        self.assertEqual(len(status["deep_model_options"]), 2)


if __name__ == "__main__":
    unittest.main()


class ReportsApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {"TRADINGAGENTS_RESULTS_DIR": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.reports = Path(self.tmp.name) / "reports"

    def _make_report(self, report_id, rating="Underweight", html=True):
        root = self.reports / report_id
        (root / "5_portfolio").mkdir(parents=True)
        (root / "1_analysts").mkdir()
        (root / "5_portfolio" / "decision.md").write_text(f"**Rating**: {rating}\n\nbody", encoding="utf-8")
        (root / "1_analysts" / "market.md").write_text("market report", encoding="utf-8")
        if html:
            (root / "complete_report.html").write_text("<html>ok</html>", encoding="utf-8")
        return root

    def _client(self):
        app = FastAPI()
        app.include_router(ta_endpoint.router, prefix="/api/v1/tradingagents")
        app.dependency_overrides[ta_endpoint.get_config_dep] = lambda: _config()
        return TestClient(app)

    def test_list_reports_newest_first_with_rating(self):
        self._make_report("AAPL_20261016_151221", "Underweight")
        self._make_report("MSFT_20261017_090000", "Buy", html=False)
        (self.reports / "junk").mkdir(parents=True)
        reports = svc.list_reports(_config())
        self.assertEqual([r["report_id"] for r in reports], ["MSFT_20261017_090000", "AAPL_20261016_151221"])
        self.assertEqual(reports[0]["rating"], "Buy")
        self.assertEqual(reports[0]["operation_advice"], "买入")
        self.assertFalse(reports[0]["has_html"])
        self.assertEqual(reports[1]["ticker"], "AAPL")
        self.assertEqual(reports[1]["created_at"], "2026-10-16T15:12:21")

    def test_read_report_sections_and_traversal_rejected(self):
        self._make_report("AAPL_20261016_151221")
        detail = svc.read_report(_config(), "AAPL_20261016_151221")
        self.assertEqual([s["key"] for s in detail["sections"]], ["market", "decision"])
        for bad in ("../../etc", "AAPL_20261016_151221/../x", "nope_20260101_000000"):
            with self.assertRaises(TradingAgentsError) as ctx:
                svc.read_report(_config(), bad)
            self.assertEqual(ctx.exception.status_code, 404)

    def test_report_endpoints(self):
        self._make_report("AAPL_20261016_151221")
        self._make_report("MSFT_20261017_090000", html=False)
        client = self._client()
        self.assertEqual(len(client.get("/api/v1/tradingagents/reports").json()["reports"]), 2)
        self.assertEqual(client.get("/api/v1/tradingagents/reports/AAPL_20261016_151221").json()["rating"], "Underweight")
        html = client.get("/api/v1/tradingagents/reports/AAPL_20261016_151221/html")
        self.assertEqual(html.status_code, 200)
        self.assertIn("ok", html.text)
        self.assertEqual(client.get("/api/v1/tradingagents/reports/MSFT_20261017_090000/html").status_code, 404)
        self.assertEqual(client.get("/api/v1/tradingagents/reports/..%2F..%2Fetc").status_code, 404)


class ResearchQueueTest(unittest.TestCase):
    """真实的 AnalysisTaskQueue + 研究队列：提交即返回、同一时间只跑一只、按顺序执行。"""

    def setUp(self):
        import threading

        from src.services.task_queue import AnalysisTaskQueue

        # 单例之外的独立实例，避免和其他测试共享任务表
        self.queue = object.__new__(AnalysisTaskQueue)
        AnalysisTaskQueue.__init__(self.queue, max_workers=1)
        self.release = threading.Event()
        self.running, self.max_running, self.order = 0, 0, []
        self.lock = threading.Lock()
        for name, value in (("_queue", []), ("_keys", {}), ("_futures", {}), ("_finished", []),
                            ("_running_task_id", None), ("_executor", None)):
            patcher = patch.object(ta_tasks, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for target in (ta_tasks, ta_endpoint):
            patcher = patch.object(target, "get_task_queue", return_value=self.queue)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(lambda: ta_tasks._executor and ta_tasks._executor.shutdown(wait=True))
        self.addCleanup(self.release.set)

    def _service(self):
        test = self

        class Service:
            def ensure_ready(self):
                return None

            def analyze(self, code, **kwargs):
                with test.lock:
                    test.running += 1
                    test.max_running = max(test.max_running, test.running)
                    test.order.append(code)
                test.release.wait(5)
                with test.lock:
                    test.running -= 1
                return {"rating": "Hold", "report_id": f"{code}_20261105_000000", "code": code}

        return Service()

    def _client(self):
        app = FastAPI()
        app.include_router(ta_endpoint.router, prefix="/api/v1/tradingagents")
        app.dependency_overrides[ta_endpoint.get_config_dep] = lambda: _config()
        return TestClient(app)

    def _wait(self, predicate):
        import time

        for _ in range(200):
            if predicate():
                return
            time.sleep(0.02)
        self.fail("condition not reached")

    def test_tasks_queue_up_and_run_one_at_a_time_in_order(self):
        service = self._service()
        tasks = [ta_tasks.submit_research(service, code) for code in ("AAPL", "MSFT", "NVDA")]
        self.assertTrue(all(t.status.value == "pending" for t in tasks))
        self._wait(lambda: ta_tasks.active_task_id() == tasks[0].task_id)
        self.assertEqual(ta_tasks.queue_position(tasks[2].task_id), 2)
        self.assertEqual([t.stock_code for t in ta_tasks.list_research_tasks()["queue"]], ["AAPL", "MSFT", "NVDA"])
        self.release.set()
        self._wait(lambda: not ta_tasks.list_research_tasks()["queue"])
        self.assertEqual(self.order, ["AAPL", "MSFT", "NVDA"])
        self.assertEqual(self.max_running, 1)
        recent = ta_tasks.list_research_tasks()["recent"]
        self.assertEqual([t.stock_code for t in recent], ["NVDA", "MSFT", "AAPL"])
        self.assertIsNone(ta_tasks.active_task_id())

    def test_duplicates_queue_limit_and_cancel(self):
        service = self._service()
        first = ta_tasks.submit_research(service, "AAPL")
        with self.assertRaises(ta_tasks.TradingAgentsQueueError) as dup:
            ta_tasks.submit_research(service, "aapl")
        self.assertEqual((dup.exception.code, dup.exception.task_id), ("tradingagents_duplicate", first.task_id))
        ta_tasks.submit_research(service, "AAPL", trade_date="2026-11-03")  # 不同研究日可以
        queued = ta_tasks.submit_research(service, "MSFT")
        self._wait(lambda: ta_tasks.active_task_id() == first.task_id)
        with self.assertRaises(ta_tasks.TradingAgentsQueueError) as running:
            ta_tasks.cancel_research(first.task_id)
        self.assertEqual(running.exception.code, "tradingagents_task_running")
        cancelled = ta_tasks.cancel_research(queued.task_id)
        self.assertEqual(cancelled.status.value, "cancelled")
        with patch.object(ta_tasks, "MAX_QUEUED", 2):
            with self.assertRaises(ta_tasks.TradingAgentsQueueError) as full:
                ta_tasks.submit_research(service, "NVDA")
        self.assertEqual(full.exception.code, "tradingagents_queue_full")
        self.release.set()
        self._wait(lambda: not ta_tasks.list_research_tasks()["queue"])
        self.assertNotIn("MSFT", self.order)

    def test_endpoint_accepts_several_codes_and_lists_and_cancels(self):
        service = self._service()
        with (
            patch.object(ta_endpoint, "TradingAgentsService", return_value=service),
            patch.object(ta_endpoint, "apply_deep_model", return_value={}),
        ):
            client = self._client()
            response = client.post("/api/v1/tradingagents/tasks", json={"stock_code": "AAPL, msft，NVDA,AAPL"})
            self.assertEqual(response.status_code, 202)
            body = response.json()
            self.assertEqual([t["stock_code"] for t in body["tasks"]], ["AAPL", "MSFT", "NVDA"])
            self.assertEqual(body["task_id"], body["tasks"][0]["task_id"])
            self.assertEqual([t["position"] for t in body["tasks"]], [0, 1, 2])
            again = client.post("/api/v1/tradingagents/tasks", json={"stock_code": "MSFT"})
            self.assertEqual(again.status_code, 409)
            self.assertEqual(again.json()["detail"]["error"], "tradingagents_duplicate")
            self._wait(lambda: ta_tasks.active_task_id() is not None)
            listed = client.get("/api/v1/tradingagents/tasks").json()
            self.assertEqual([t["status"] for t in listed["queue"]], ["processing", "pending", "pending"])
            nvda = body["tasks"][2]["task_id"]
            self.assertEqual(client.delete(f"/api/v1/tradingagents/tasks/{nvda}").json()["status"], "cancelled")
            running_id = body["tasks"][0]["task_id"]
            self.assertEqual(client.delete(f"/api/v1/tradingagents/tasks/{running_id}").status_code, 409)
            self.assertEqual(client.get("/api/v1/tradingagents/running").json()["task_id"], running_id)
            too_many = ",".join(f"T{i}" for i in range(11))
            self.assertEqual(client.post("/api/v1/tradingagents/tasks", json={"stock_code": too_many}).status_code, 400)
            self.release.set()
            self._wait(lambda: not client.get("/api/v1/tradingagents/tasks").json()["queue"])
            recent = client.get("/api/v1/tradingagents/tasks").json()["recent"]
            done = next(t for t in recent if t["stock_code"] == "AAPL")
            self.assertEqual((done["rating"], done["report_id"]), ("Hold", "AAPL_20261105_000000"))

    def test_failed_research_leaves_the_queue(self):
        class Boom:
            def analyze(self, code, **kwargs):
                raise RuntimeError("boom")

        task = ta_tasks.submit_research(Boom(), "AAPL")
        self._wait(lambda: not ta_tasks.list_research_tasks()["queue"])
        self.assertEqual(self.queue.get_task(task.task_id).status.value, "failed")
        ta_tasks.submit_research(Boom(), "AAPL")  # 失败后可以再提交


class PolymarketReferenceTest(unittest.TestCase):
    def test_normalize_topics_dedupes_and_limits(self):
        self.assertEqual(svc._normalize_topics([" Anthropic  IPO ", "anthropic ipo", "", "OpenAI"]), ["Anthropic IPO", "OpenAI"])
        with self.assertRaises(TradingAgentsError):
            svc._normalize_topics([f"t{i}" for i in range(6)])

    def test_inject_context_appends_marked_block_to_every_run_state(self):
        from src.services import tradingagents_polymarket as pm

        graph = SimpleNamespace(create_run_state=lambda *a, **k: {"instrument_context": "ticker NVDA"})
        svc._inject_context(graph, "## Polymarket ref")
        context = graph.create_run_state("NVDA", "2026-10-20")["instrument_context"]
        self.assertEqual(context, "ticker NVDA\n\n" + pm.mark_reference("## Polymarket ref"))
        # 非新闻/组合经理角色读到的是去掉全文后的一行指引
        self.assertEqual(pm.strip_reference(context), "ticker NVDA\n\n" + pm.REFERENCE_POINTER)

    def test_analyze_injects_reference_and_saves_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_md = Path(tmp) / "NVDA_20261020_152056" / "complete_report.md"
            report_md.parent.mkdir()
            report_md.write_text("# r", encoding="utf-8")
            created = {}

            class FakeGraph:
                def __init__(self, selected_analysts, config):
                    created["graph"] = self

                def create_run_state(self, *args, **kwargs):
                    return {"instrument_context": "NVDA"}

                def propagate(self, ticker, date):
                    created["state"] = self.create_run_state(ticker, date)
                    return {"final_trade_decision": "ok"}, "Buy"

                def save_reports(self, state, ticker):
                    return report_md

            modules = _fake_tradingagents_modules(FakeGraph)
            with _clean_env(), patch.dict(sys.modules, modules), \
                    patch("src.services.tradingagents_proxy.install_social_proxy", return_value=None), \
                    _skip_gpt_structured_output(), \
                    patch("src.services.tradingagents_polymarket.build_reference",
                          return_value=("## markets for Anthropic IPO", ["Fed decision", "Anthropic IPO"])):
                result = TradingAgentsService(_config(litellm_model="deepseek/deepseek-chat")).analyze(
                    "NVDA", trade_date="2026-10-20", polymarket_topics=["Anthropic IPO"]
                )
            self.assertIn("## markets for Anthropic IPO", created["state"]["instrument_context"])
            self.assertEqual(result["polymarket_topics"], ["Fed decision", "Anthropic IPO"])
            saved = report_md.parent / "0_reference" / "polymarket.md"
            self.assertIn("Anthropic IPO", saved.read_text(encoding="utf-8"))
