import { beforeEach, describe, expect, it, vi } from 'vitest';
import { getDuplicateTaskId, tradingAgentsApi } from '../tradingAgents';

const { get, post, del } = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  del: vi.fn(),
}));

vi.mock('../index', () => ({
  default: {
    get,
    post,
    delete: del,
  },
}));

describe('tradingAgentsApi', () => {
  beforeEach(() => {
    get.mockReset();
    post.mockReset();
    del.mockReset();
  });

  it('submits a research task with snake_case payload', async () => {
    post.mockResolvedValueOnce({
      data: { task_id: 't1', trace_id: 't1', status: 'pending', message: 'ok', stock_code: 'AAPL' },
    });

    const accepted = await tradingAgentsApi.startTask({ stockCode: 'AAPL', analysts: ['market', 'news'] });

    expect(post).toHaveBeenCalledWith('/api/v1/tradingagents/tasks', {
      stock_code: 'AAPL',
      trade_date: undefined,
      analysts: ['market', 'news'],
      polymarket_topics: undefined,
      use_default_polymarket: true,
      deep_model: undefined,
    });

    post.mockResolvedValueOnce({ data: { task_id: 't2' } });
    await tradingAgentsApi.startTask({
      stockCode: 'NVDA',
      polymarketTopics: ['Anthropic IPO'],
      deepModel: 'openai_compatible:gpt-6.1-sol',
    });
    expect(post).toHaveBeenLastCalledWith('/api/v1/tradingagents/tasks', expect.objectContaining({
      polymarket_topics: ['Anthropic IPO'],
      deep_model: 'openai_compatible:gpt-6.1-sol',
    }));
    expect(accepted.taskId).toBe('t1');
  });

  it('maps task result and report list to camelCase', async () => {
    get.mockResolvedValueOnce({
      data: {
        task_id: 't1',
        status: 'completed',
        progress: 100,
        result: { ticker: 'AAPL', rating: 'Underweight', operation_advice: '减仓', report_id: 'AAPL_20261016_151221' },
      },
    });
    const task = await tradingAgentsApi.getTask('t1');
    expect(get).toHaveBeenCalledWith('/api/v1/tradingagents/tasks/t1');
    expect(task.result?.reportId).toBe('AAPL_20261016_151221');
    expect(task.result?.operationAdvice).toBe('减仓');

    get.mockResolvedValueOnce({
      data: { reports: [{ report_id: 'AAPL_20261016_151221', ticker: 'AAPL', has_html: true, created_at: '2026-10-16T15:12:21' }] },
    });
    const reports = await tradingAgentsApi.listReports(20);
    expect(get).toHaveBeenLastCalledWith('/api/v1/tradingagents/reports', { params: { limit: 20 } });
    expect(reports[0].hasHtml).toBe(true);
    expect(tradingAgentsApi.reportHtmlUrl('AAPL_20261016_151221')).toBe(
      '/api/v1/tradingagents/reports/AAPL_20261016_151221/html',
    );
  });

  it('reads the running task id and the duplicate task id from a 409', async () => {
    get.mockResolvedValueOnce({ data: { task_id: null } });
    expect(await tradingAgentsApi.getRunningTaskId()).toBeNull();

    const duplicate = {
      response: { status: 409, data: { detail: { error: 'tradingagents_duplicate', detail: { task_id: 'queued-1' } } } },
    };
    expect(getDuplicateTaskId(duplicate)).toBe('queued-1');
    expect(getDuplicateTaskId({ response: { status: 409, data: { detail: { error: 'tradingagents_queue_full' } } } })).toBeNull();
    expect(getDuplicateTaskId({ response: { status: 500, data: {} } })).toBeNull();
  });

  it('lists and cancels queued research tasks', async () => {
    get.mockResolvedValueOnce({
      data: {
        queue: [{ task_id: 'a', stock_code: 'AAPL', status: 'processing', started_at: '2026-11-05T10:00:00' },
          { task_id: 'b', stock_code: 'MSFT', status: 'pending' }],
        recent: [{ task_id: 'c', stock_code: 'NVDA', status: 'completed', rating: 'Hold', report_id: 'NVDA_20261105_090000' }],
        max_queued: 10,
      },
    });
    const listed = await tradingAgentsApi.listTasks();
    expect(get).toHaveBeenCalledWith('/api/v1/tradingagents/tasks');
    expect(listed.queue[0].startedAt).toBe('2026-11-05T10:00:00');
    expect(listed.recent[0].reportId).toBe('NVDA_20261105_090000');
    expect(listed.maxQueued).toBe(10);

    del.mockResolvedValueOnce({ data: {} });
    await tradingAgentsApi.cancelTask('b');
    expect(del).toHaveBeenCalledWith('/api/v1/tradingagents/tasks/b');
  });
});
