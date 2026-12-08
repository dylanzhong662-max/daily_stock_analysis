import apiClient from './index';
import { API_BASE_URL } from '../utils/constants';
import { toCamelCase } from './utils';

export type TradingAgentsAnalyst = 'market' | 'social' | 'news' | 'fundamentals';

export const TRADINGAGENTS_ANALYSTS: TradingAgentsAnalyst[] = ['market', 'social', 'news', 'fundamentals'];

export type TradingAgentsStatus = {
  enabled: boolean;
  available: boolean;
  version?: string | null;
  analysts: TradingAgentsAnalyst[];
  polymarketDefaultTopics?: string[];
  polymarketTickerTopic?: boolean;
  deepModelOptions?: { id: string; label: string }[];
  deepModelDefault?: string | null;
};

export type TradingAgentsQueuedTask = {
  taskId: string;
  traceId: string;
  status: string;
  message: string;
  stockCode: string;
  /** 排在前面的任务数（含正在运行的）。 */
  position?: number | null;
};

export type TradingAgentsTaskAccepted = TradingAgentsQueuedTask & {
  tasks: TradingAgentsQueuedTask[];
};

export type TradingAgentsQueueItem = {
  taskId: string;
  stockCode: string;
  status: 'pending' | 'processing' | 'completed' | 'failed' | 'cancelled' | string;
  message?: string | null;
  error?: string | null;
  createdAt?: string | null;
  startedAt?: string | null;
  completedAt?: string | null;
  rating?: string | null;
  reportId?: string | null;
};

export type TradingAgentsQueue = {
  queue: TradingAgentsQueueItem[];
  recent: TradingAgentsQueueItem[];
  maxQueued: number;
};

export type TradingAgentsResult = {
  code: string;
  ticker: string;
  tradeDate: string;
  rating: string;
  operationAdvice: string;
  reportId?: string | null;
  deepThinkLlm?: string | null;
  quickThinkLlm?: string | null;
  dataSource?: string | null;
  finalTradeDecision?: string;
};

export type TradingAgentsTaskStatus = {
  taskId: string;
  traceId?: string | null;
  status: 'pending' | 'processing' | 'completed' | 'failed' | 'cancelled' | string;
  progress: number;
  message?: string | null;
  error?: string | null;
  result?: TradingAgentsResult | null;
};

export type TradingAgentsReportSummary = {
  reportId: string;
  ticker: string;
  createdAt?: string | null;
  rating?: string | null;
  operationAdvice?: string | null;
  hasHtml: boolean;
};

export type TradingAgentsReportSection = {
  key: string;
  title: string;
  content: string;
};

export type TradingAgentsReportDetail = TradingAgentsReportSummary & {
  sections: TradingAgentsReportSection[];
};

export type StartTradingAgentsTaskPayload = {
  stockCode: string;
  tradeDate?: string;
  analysts?: TradingAgentsAnalyst[];
  polymarketTopics?: string[];
  useDefaultPolymarket?: boolean;
  deepModel?: string;
};

export type ScorecardSource = 'all' | 'manual' | 'pool';
export type BaselineName = 'momentum' | 'consensus';
export type BaselineDirection = 'bullish' | 'bearish' | 'neutral' | null;

/** 看多样本平均 alpha − 看空样本平均 alpha（百分点）。 */
export type ScorecardSpread = {
  bullN: number;
  bearN: number;
  bullAvgAlphaPct: number | null;
  bearAvgAlphaPct: number | null;
  spreadPct: number | null;
  sePct: number | null;
};

/** 信号与 alpha 的 Spearman 秩相关；样本少于 5 个或信号全相同时为 null。 */
export type ScorecardRankIc = {
  ic: number;
  n: number;
  t: number | null;
};

export type ScorecardHorizon = {
  days: number;
  n: number;
  uniqueTickers: number;
  lowSample: boolean;
  byRating: {
    rating: string;
    n: number;
    hitRate: number;
    avgAlphaPct: number | null;
    sectorN: number;
    avgAlphaSectorPct: number | null;
  }[];
  spread: ScorecardSpread | null;
  /** 5 档评级（Buy 2 … Sell −2）对 alpha；旧版服务端没有这个字段。 */
  rankIc?: ScorecardRankIc | null;
  baselines: Record<BaselineName, {
    covered: number;
    spread: ScorecardSpread | null;
    agreement: number | null;
    agreementN: number;
    rankIc?: ScorecardRankIc | null;
  }>;
};

export type ScorecardReportRow = {
  reportId: string;
  ticker: string;
  tradeDate: string;
  rating?: string | null;
  source: 'manual' | 'pool';
  /** 只含已到期的窗口。 */
  windows: { days: number; alphaPct: number | null; alphaSectorPct: number | null }[];
  sectorBenchmark?: string | null;
  baselines: Record<BaselineName, BaselineDirection>;
};

export type TradingAgentsScorecard = {
  source: ScorecardSource;
  samples: number;
  uniqueTickers: number;
  sources: Record<'manual' | 'pool', number>;
  ratingDistribution: { rating: string; count: number }[];
  ratingSkew: { rating: string; share: number } | null;
  minSamples: number;
  /** 5 / 20 / 60 个交易日。 */
  horizons: ScorecardHorizon[];
  reports: ScorecardReportRow[];
};

const BASE = '/api/v1/tradingagents';

export const tradingAgentsApi = {
  getStatus: async (): Promise<TradingAgentsStatus> => {
    const response = await apiClient.get(`${BASE}/status`);
    return toCamelCase<TradingAgentsStatus>(response.data);
  },

  startTask: async (payload: StartTradingAgentsTaskPayload): Promise<TradingAgentsTaskAccepted> => {
    const response = await apiClient.post(`${BASE}/tasks`, {
      stock_code: payload.stockCode,
      trade_date: payload.tradeDate || undefined,
      analysts: payload.analysts,
      polymarket_topics: payload.polymarketTopics?.length ? payload.polymarketTopics : undefined,
      use_default_polymarket: payload.useDefaultPolymarket ?? true,
      deep_model: payload.deepModel || undefined,
    });
    return toCamelCase<TradingAgentsTaskAccepted>(response.data);
  },

  getTask: async (taskId: string): Promise<TradingAgentsTaskStatus> => {
    const response = await apiClient.get(`${BASE}/tasks/${encodeURIComponent(taskId)}`);
    return toCamelCase<TradingAgentsTaskStatus>(response.data);
  },

  listTasks: async (): Promise<TradingAgentsQueue> => {
    const response = await apiClient.get(`${BASE}/tasks`);
    return toCamelCase<TradingAgentsQueue>(response.data);
  },

  cancelTask: async (taskId: string): Promise<void> => {
    await apiClient.delete(`${BASE}/tasks/${encodeURIComponent(taskId)}`);
  },

  getRunningTaskId: async (): Promise<string | null> => {
    const response = await apiClient.get(`${BASE}/running`);
    return toCamelCase<{ taskId: string | null }>(response.data).taskId ?? null;
  },

  listReports: async (limit = 50): Promise<TradingAgentsReportSummary[]> => {
    const response = await apiClient.get(`${BASE}/reports`, { params: { limit } });
    return toCamelCase<{ reports: TradingAgentsReportSummary[] }>(response.data).reports ?? [];
  },

  getReport: async (reportId: string): Promise<TradingAgentsReportDetail> => {
    const response = await apiClient.get(`${BASE}/reports/${encodeURIComponent(reportId)}`);
    return toCamelCase<TradingAgentsReportDetail>(response.data);
  },

  getScorecard: async (source: ScorecardSource = 'all'): Promise<TradingAgentsScorecard> => {
    const response = await apiClient.get(`${BASE}/scorecard`, { params: { source } });
    return toCamelCase<TradingAgentsScorecard>(response.data);
  },

  reportHtmlUrl: (reportId: string): string => `${API_BASE_URL}${BASE}/reports/${encodeURIComponent(reportId)}/html`,
};

/** 409 tradingagents_duplicate 响应里已在队列中的任务 id。 */
export function getDuplicateTaskId(error: unknown): string | null {
  const detail = (error as { response?: { status?: number; data?: { detail?: { error?: string; detail?: { task_id?: string } } } } })
    ?.response;
  if (detail?.status !== 409 || detail.data?.detail?.error !== 'tradingagents_duplicate') {
    return null;
  }
  return detail.data.detail.detail?.task_id ?? null;
}
