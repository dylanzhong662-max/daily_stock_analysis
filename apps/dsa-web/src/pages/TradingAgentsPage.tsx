import type React from 'react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BrainCircuit, ExternalLink, History, Loader2, RefreshCw } from 'lucide-react';
import { getParsedApiError, type ParsedApiError } from '../api/error';
import {
  TRADINGAGENTS_ANALYSTS,
  getDuplicateTaskId,
  tradingAgentsApi,
  type TradingAgentsAnalyst,
  type TradingAgentsQueue,
  type TradingAgentsReportDetail,
  type TradingAgentsReportSummary,
  type TradingAgentsStatus,
} from '../api/tradingAgents';
import {
  ApiErrorAlert,
  AppPage,
  Badge,
  Button,
  Card,
  Checkbox,
  Collapsible,
  EmptyState,
  InlineAlert,
  Input,
  PageHeader,
  Select,
} from '../components/common';
import { ReportMarkdownBody } from '../components/report/ReportMarkdownBody';
import { ResearchQueueCard } from '../components/tradingagents/ResearchQueueCard';
import { TradingAgentsScorecard } from '../components/tradingagents/TradingAgentsScorecard';
import { ratingVariant } from '../components/tradingagents/rating';

const POLL_INTERVAL_MS = 3000;

const ANALYST_LABELS: Record<TradingAgentsAnalyst, string> = {
  market: '技术面',
  social: '情绪面（Reddit，经代理）',
  news: '新闻面',
  fundamentals: '基本面',
};

function formatTime(value?: string | null): string {
  if (!value) {
    return '';
  }
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString('zh-CN', { hour12: false });
}

const TradingAgentsPage: React.FC = () => {
  const [status, setStatus] = useState<TradingAgentsStatus | null>(null);
  const [statusError, setStatusError] = useState<ParsedApiError | null>(null);
  const [stockCode, setStockCode] = useState('');
  const [tradeDate, setTradeDate] = useState('');
  const [polymarketTopics, setPolymarketTopics] = useState('');
  const [useDefaultPolymarket, setUseDefaultPolymarket] = useState(true);
  const [analysts, setAnalysts] = useState<TradingAgentsAnalyst[]>(['market', 'news', 'fundamentals']);
  const [deepModel, setDeepModel] = useState('');

  const [queue, setQueue] = useState<TradingAgentsQueue>({ queue: [], recent: [], maxQueued: 10 });
  const [cancelling, setCancelling] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<ParsedApiError | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [scorecardKey, setScorecardKey] = useState(0);
  const seenFinished = useRef<Set<string> | null>(null);

  const [reports, setReports] = useState<TradingAgentsReportSummary[]>([]);
  const [reportsLoading, setReportsLoading] = useState(false);
  const [report, setReport] = useState<TradingAgentsReportDetail | null>(null);
  const [reportLoading, setReportLoading] = useState(false);

  const busy = queue.queue.length > 0;
  const ready = Boolean(status?.enabled && status?.available);

  const loadReports = useCallback(async () => {
    setReportsLoading(true);
    try {
      setReports(await tradingAgentsApi.listReports(50));
    } catch (err) {
      setError(getParsedApiError(err));
    } finally {
      setReportsLoading(false);
    }
  }, []);

  const openReport = useCallback(async (reportId: string) => {
    setReportLoading(true);
    setError(null);
    try {
      setReport(await tradingAgentsApi.getReport(reportId));
    } catch (err) {
      setError(getParsedApiError(err));
    } finally {
      setReportLoading(false);
    }
  }, []);

  const reportOpen = useRef(false);
  useEffect(() => {
    reportOpen.current = report !== null;
  }, [report]);

  // 初始化：状态、历史报告
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const nextStatus = await tradingAgentsApi.getStatus();
        if (!active) return;
        setStatus(nextStatus);
        if (nextStatus.analysts?.length) {
          setAnalysts(nextStatus.analysts.filter((a) => TRADINGAGENTS_ANALYSTS.includes(a)));
        }
        setDeepModel(nextStatus.deepModelDefault ?? nextStatus.deepModelOptions?.[0]?.id ?? '');
      } catch (err) {
        if (active) setStatusError(getParsedApiError(err));
      }
    })();
    void loadReports();
    return () => {
      active = false;
    };
  }, [loadReports]);

  // 轮询研究队列：有新完成的任务时刷新历史与成绩单；没在看报告时自动打开刚完成的那份
  const loadQueue = useCallback(async () => {
    const next = await tradingAgentsApi.listTasks();
    setQueue(next);
    // 只记已结束的任务：刚结束的任务可能先以 processing 出现在 recent 里，下一轮才变成 completed
    const settled = next.recent.filter((t) => ['completed', 'failed', 'cancelled'].includes(t.status));
    if (seenFinished.current === null) {
      seenFinished.current = new Set(settled.map((t) => t.taskId));
      return;
    }
    const fresh = settled.filter((t) => t.status === 'completed' && !seenFinished.current?.has(t.taskId));
    settled.forEach((t) => seenFinished.current?.add(t.taskId));
    if (fresh.length) {
      setNotice(fresh.map((t) => `${t.stockCode} 研究完成：${t.rating ?? '—'}`).join('；'));
      setScorecardKey((k) => k + 1);
      await loadReports();
      const latest = fresh[0];
      if (!reportOpen.current && latest.reportId) {
        await openReport(latest.reportId);
      }
    }
  }, [loadReports, openReport]);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof window.setTimeout> | undefined;
    const poll = async () => {
      try {
        await loadQueue();
      } catch {
        // 轮询失败下次再试
      }
      if (active) timer = window.setTimeout(poll, POLL_INTERVAL_MS);
    };
    void poll();
    return () => {
      active = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [loadQueue]);

  const canSubmit = useMemo(
    () => ready && !submitting && stockCode.trim().length > 0 && analysts.length > 0,
    [ready, submitting, stockCode, analysts],
  );

  const toggleAnalyst = (analyst: TradingAgentsAnalyst, checked: boolean) => {
    setAnalysts((prev) => {
      const next = checked ? [...prev, analyst] : prev.filter((a) => a !== analyst);
      return TRADINGAGENTS_ANALYSTS.filter((a) => next.includes(a));
    });
  };

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!canSubmit) return;
    setSubmitting(true);
    setError(null);
    setNotice(null);
    try {
      const accepted = await tradingAgentsApi.startTask({
        stockCode: stockCode.trim().toUpperCase(),
        tradeDate: tradeDate || undefined,
        analysts,
        polymarketTopics: polymarketTopics
          .split(/[,，\n]/)
          .map((t) => t.trim())
          .filter(Boolean),
        useDefaultPolymarket,
        deepModel: deepModel || undefined,
      });
      setNotice(accepted.message);
      setStockCode('');
      await loadQueue();
    } catch (err) {
      const duplicateId = getDuplicateTaskId(err);
      setError(getParsedApiError(err));
      if (duplicateId) await loadQueue();
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async (taskId: string) => {
    setCancelling(taskId);
    try {
      await tradingAgentsApi.cancelTask(taskId);
      await loadQueue();
    } catch (err) {
      setError(getParsedApiError(err));
    } finally {
      setCancelling(null);
    }
  };

  const decision = report?.sections.find((s) => s.key === 'decision');
  const otherSections = report?.sections.filter((s) => s.key !== 'decision') ?? [];

  return (
    <AppPage>
      <PageHeader
        eyebrow="TradingAgents"
        title="多智能体深度研究"
        description="分析师团队 → 多空辩论 → 交易员 → 风控评审 → 组合经理，给出 5 档评级。数据来自 FMP / SEC（仅美股），分析师与辩论用 DeepSeek，研究经理与组合经理的模型可选。"
      />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="flex min-w-0 flex-col gap-6">
          <Card title="发起研究" padding="md">
            {statusError ? <ApiErrorAlert error={statusError} /> : null}
            {status && !ready ? (
              <InlineAlert
                variant="warning"
                title="TradingAgents 不可用"
                message={!status.enabled ? '服务端未启用（TRADINGAGENTS_ENABLED=false）' : '服务端未安装 TradingAgents 依赖'}
              />
            ) : null}
            <form className="flex flex-col gap-4" onSubmit={handleSubmit}>
              <div className="grid gap-4 sm:grid-cols-2">
                <Input
                  label="股票代码"
                  placeholder="如 AAPL，或 AAPL,NVDA,MSFT"
                  hint="可输入多个，用逗号分隔，依次排队研究；当前 FMP 套餐仅支持美股"
                  value={stockCode}
                  onChange={(e) => setStockCode(e.target.value)}
                  disabled={submitting}
                />
                <Input
                  label="分析日期（可选）"
                  type="date"
                  hint="留空为今天，不能晚于今天"
                  value={tradeDate}
                  onChange={(e) => setTradeDate(e.target.value)}
                  disabled={submitting}
                />
              </div>
              <div className="flex flex-col gap-2 rounded-xl border border-border/60 p-3">
                <Checkbox
                  label="自动加入 Polymarket 预测市场参考"
                  checked={useDefaultPolymarket}
                  onChange={(e) => setUseDefaultPolymarket(e.target.checked)}
                  disabled={submitting}
                />
                {useDefaultPolymarket ? (
                  <div className="flex flex-wrap items-center gap-1.5">
                    {(status?.polymarketDefaultTopics ?? []).map((topic) => (
                      <Badge key={topic}>{topic}</Badge>
                    ))}
                    {status?.polymarketTickerTopic ? (
                      <Badge variant="info">{stockCode.trim().toUpperCase() || '本股代码'}</Badge>
                    ) : null}
                  </div>
                ) : null}
                <Input
                  label="额外主题（可选）"
                  placeholder="如 Nvidia GTC, Stargate"
                  hint="逗号分隔，最多 5 个，与上面的默认主题合并；预测市场隐含概率会作为所有分析角色的参考"
                  value={polymarketTopics}
                  onChange={(e) => setPolymarketTopics(e.target.value)}
                  disabled={submitting}
                />
              </div>
              {status?.deepModelOptions?.length ? (
                <Select
                  label="研究经理 / 组合经理模型"
                  value={deepModel}
                  onChange={setDeepModel}
                  options={status.deepModelOptions.map((o) => ({ value: o.id, label: o.label }))}
                  disabled={submitting}
                />
              ) : null}
              <div className="flex flex-wrap gap-x-6 gap-y-2">
                {TRADINGAGENTS_ANALYSTS.map((analyst) => (
                  <Checkbox
                    key={analyst}
                    label={ANALYST_LABELS[analyst]}
                    checked={analysts.includes(analyst)}
                    onChange={(e) => toggleAnalyst(analyst, e.target.checked)}
                    disabled={submitting}
                  />
                ))}
              </div>
              <div className="flex items-center gap-3">
                <Button type="submit" variant="primary" disabled={!canSubmit} isLoading={submitting}>
                  <BrainCircuit className="h-4 w-4" />
                  {busy ? '加入队列' : '开始研究'}
                </Button>
                <span className="text-xs text-secondary-text">每只约 7–10 分钟；研究进行中也可以继续添加，按顺序执行</span>
              </div>
            </form>
          </Card>

          <ResearchQueueCard
            queue={queue}
            cancelling={cancelling}
            onCancel={(taskId) => void handleCancel(taskId)}
            onOpenReport={(reportId) => void openReport(reportId)}
          />

          {notice ? <InlineAlert variant="success" message={notice} /> : null}
          {error ? <ApiErrorAlert error={error} onDismiss={() => setError(null)} /> : null}

          {reportLoading ? (
            <Card padding="md">
              <div className="flex items-center gap-2 text-sm text-secondary-text">
                <Loader2 className="h-4 w-4 animate-spin" /> 正在加载报告…
              </div>
            </Card>
          ) : report ? (
            <Card padding="md">
              <div className="mb-4 flex flex-wrap items-center gap-3">
                <h2 className="text-lg font-semibold text-foreground">{report.ticker}</h2>
                <Badge variant={ratingVariant(report.rating)} size="md">
                  {report.rating || '未给出评级'}
                </Badge>
                {report.operationAdvice ? <span className="text-sm text-foreground">{report.operationAdvice}</span> : null}
                <span className="text-xs text-secondary-text">{formatTime(report.createdAt)}</span>
                {report.hasHtml ? (
                  <a
                    className="ml-auto inline-flex items-center gap-1 text-sm text-cyan hover:underline"
                    href={tradingAgentsApi.reportHtmlUrl(report.reportId)}
                    target="_blank"
                    rel="noreferrer"
                  >
                    打开完整报告 <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                ) : null}
              </div>
              {decision ? (
                <ReportMarkdownBody content={decision.content} testId="tradingagents-decision" />
              ) : (
                <p className="text-sm text-secondary-text">报告中没有组合经理决策。</p>
              )}
              {otherSections.length ? (
                <div className="mt-6 flex flex-col gap-3">
                  {otherSections.map((section) => (
                    <Collapsible key={section.key} title={section.title}>
                      <ReportMarkdownBody content={section.content} />
                    </Collapsible>
                  ))}
                </div>
              ) : null}
            </Card>
          ) : (
            <EmptyState
              icon={<BrainCircuit className="h-6 w-6" />}
              title="还没有选中报告"
              description="发起一次研究，或在右侧历史中选择一份报告查看。"
            />
          )}
        </div>

        <Card padding="sm" className="h-fit">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-foreground">
              <History className="h-4 w-4" /> 历史报告
            </h2>
            <Button variant="ghost" size="xsm" onClick={() => void loadReports()} disabled={reportsLoading} aria-label="刷新历史">
              <RefreshCw className={reportsLoading ? 'h-3.5 w-3.5 animate-spin' : 'h-3.5 w-3.5'} />
            </Button>
          </div>
          {reports.length === 0 ? (
            <p className="py-6 text-center text-xs text-secondary-text">{reportsLoading ? '加载中…' : '暂无报告'}</p>
          ) : (
            <ul className="flex max-h-[70vh] flex-col gap-1 overflow-y-auto">
              {reports.map((item) => (
                <li key={item.reportId}>
                  <button
                    type="button"
                    onClick={() => void openReport(item.reportId)}
                    className={`flex w-full items-center justify-between gap-2 rounded-lg px-3 py-2 text-left transition-colors hover:bg-hover ${
                      report?.reportId === item.reportId ? 'bg-hover' : ''
                    }`}
                  >
                    <span className="min-w-0">
                      <span className="block text-sm font-medium text-foreground">{item.ticker}</span>
                      <span className="block text-xs text-secondary-text">{formatTime(item.createdAt)}</span>
                    </span>
                    <Badge variant={ratingVariant(item.rating)}>{item.rating || '—'}</Badge>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <div className="mt-6">
        <TradingAgentsScorecard key={scorecardKey} />
      </div>
    </AppPage>
  );
};

export default TradingAgentsPage;
