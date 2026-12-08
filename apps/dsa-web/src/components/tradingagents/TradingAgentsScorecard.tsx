import type React from 'react';
import { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { getParsedApiError, type ParsedApiError } from '../../api/error';
import {
  tradingAgentsApi,
  type BaselineDirection,
  type BaselineName,
  type ScorecardHorizon,
  type ScorecardRankIc,
  type ScorecardSource,
  type ScorecardSpread,
  type TradingAgentsScorecard as ScorecardData,
} from '../../api/tradingAgents';
import { ApiErrorAlert, Badge, Button, Card, InlineAlert, Select, StatCard } from '../common';
import { ratingVariant } from './rating';

const SOURCE_OPTIONS: { value: ScorecardSource; label: string }[] = [
  { value: 'all', label: '全部报告' },
  { value: 'pool', label: '只看固定观察池' },
  { value: 'manual', label: '只看手动研究' },
];

const BASELINE_LABELS: Record<BaselineName, string> = {
  momentum: '12-1 月动量',
  consensus: '分析师共识',
};

const DIRECTION_LABELS: Record<Exclude<BaselineDirection, null>, string> = {
  bullish: '多',
  bearish: '空',
  neutral: '中性',
};

const TH = 'px-3 py-2 font-medium';
const TD = 'whitespace-nowrap px-3 py-2';

function signed(value: number | null | undefined, unit = '%'): string {
  if (value === null || value === undefined) return '—';
  return `${value > 0 ? '+' : ''}${value.toFixed(2)}${unit}`;
}

function percent(value: number | null | undefined): string {
  return value === null || value === undefined ? '—' : `${Math.round(value * 100)}%`;
}

function spreadText(spread: ScorecardSpread | null): string {
  if (!spread) return '—';
  return `${signed(spread.spreadPct, ' pp')}${spread.sePct !== null ? ` ± ${spread.sePct.toFixed(2)}` : ''}`;
}

function spreadHint(spread: ScorecardSpread | null, horizon?: ScorecardHorizon): string {
  if (!horizon || horizon.n === 0) return '窗口还没有到期的样本';
  if (!spread) return `需要同时有看多和看空的样本（已到期 ${horizon.n} 个）`;
  return `看多 ${spread.bullN} 个 ${signed(spread.bullAvgAlphaPct)}，看空 ${spread.bearN} 个 ${signed(spread.bearAvgAlphaPct)}`;
}

function icText(rankIc: ScorecardRankIc | null | undefined): string {
  if (!rankIc) return '—';
  const t = rankIc.t !== null ? `t ${rankIc.t.toFixed(1)}，` : '';
  return `${rankIc.ic > 0 ? '+' : ''}${rankIc.ic.toFixed(2)}（${t}n ${rankIc.n}）`;
}

const HorizonTable: React.FC<{ horizon: ScorecardHorizon }> = ({ horizon }) => (
  <div className="overflow-x-auto rounded-xl border border-border/60">
    <table className="min-w-full divide-y divide-border/70 text-sm">
      <caption className="px-3 py-2 text-left text-sm font-medium text-foreground">
        {horizon.days} 个交易日 · 已到期 {horizon.n} 个（{horizon.uniqueTickers} 只股票）
        {horizon.rankIc ? <span className="ml-2 font-normal text-secondary-text">Rank IC {icText(horizon.rankIc)}</span> : null}
        {horizon.lowSample && horizon.n > 0 ? <span className="ml-2 text-xs text-secondary-text">样本不足，仅供参考</span> : null}
      </caption>
      <thead className="bg-surface-2/70 text-left text-xs text-secondary-text">
        <tr>
          <th className={TH}>评级</th>
          <th className={`${TH} text-right`}>样本</th>
          <th className={`${TH} text-right`}>命中率</th>
          <th className={`${TH} text-right`}>平均 alpha（vs SPY）</th>
          <th className={`${TH} text-right`}>平均 alpha（vs 板块 ETF）</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-border/50">
        {horizon.byRating.length === 0 ? (
          <tr>
            <td colSpan={5} className="px-3 py-4 text-center text-secondary-text">暂无到期样本</td>
          </tr>
        ) : (
          horizon.byRating.map((row) => (
            <tr key={row.rating} className="hover:bg-hover/60">
              <td className={TD}><Badge variant={ratingVariant(row.rating)}>{row.rating}</Badge></td>
              <td className={`${TD} text-right text-foreground`}>{row.n}</td>
              <td className={`${TD} text-right text-foreground`}>{percent(row.hitRate)}</td>
              <td className={`${TD} text-right text-foreground`}>{signed(row.avgAlphaPct)}</td>
              <td className={`${TD} text-right text-secondary-text`}>
                {row.sectorN ? `${signed(row.avgAlphaSectorPct)}（${row.sectorN}）` : '—'}
              </td>
            </tr>
          ))
        )}
      </tbody>
    </table>
  </div>
);

export const TradingAgentsScorecard: React.FC = () => {
  const [source, setSource] = useState<ScorecardSource>('all');
  const [data, setData] = useState<ScorecardData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<ParsedApiError | null>(null);

  const load = useCallback(async (next: ScorecardSource) => {
    setLoading(true);
    setError(null);
    try {
      setData(await tradingAgentsApi.getScorecard(next));
    } catch (err) {
      setError(getParsedApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load(source);
  }, [load, source]);

  const horizon = (days: number) => data?.horizons.find((h) => h.days === days);
  const maxCount = Math.max(1, ...(data?.ratingDistribution.map((d) => d.count) ?? [1]));
  const ratedTotal = data?.ratingDistribution.filter((d) => d.rating !== 'unknown').reduce((sum, d) => sum + d.count, 0) ?? 0;

  return (
    <Card title="研究成绩单" padding="md">
      <p className="mb-4 text-sm text-secondary-text">
        评级之后的真实涨跌：个股收益减去 SPY 同期收益（alpha）。同股同日多次研究只取最新一份。
      </p>
      <div className="mb-4 flex flex-wrap items-end gap-3">
        <Select
          label="样本来源"
          value={source}
          onChange={(value) => setSource(value as ScorecardSource)}
          options={SOURCE_OPTIONS}
          className="w-56"
        />
        <Button variant="ghost" size="sm" onClick={() => void load(source)} disabled={loading} aria-label="刷新成绩单">
          <RefreshCw className={loading ? 'h-4 w-4 animate-spin' : 'h-4 w-4'} />
          刷新
        </Button>
        <span className="text-xs text-secondary-text">评估每 6 小时更新一次；20 / 60 日窗口要等对应交易日走完才计入</span>
      </div>

      {error ? <ApiErrorAlert error={error} onDismiss={() => setError(null)} /> : null}

      {data ? (
        <div className="flex flex-col gap-5">
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {[5, 20, 60].map((days) => (
              <StatCard
                key={days}
                label={`看多−看空差 · ${days} 日`}
                value={spreadText(horizon(days)?.spread ?? null)}
                hint={spreadHint(horizon(days)?.spread ?? null, horizon(days))}
              />
            ))}
            <StatCard
              label="研究样本"
              value={`${data.samples} 份`}
              hint={`${data.uniqueTickers} 只股票 · 观察池 ${data.sources.pool} · 手动 ${data.sources.manual}`}
            />
          </div>
          <p className="text-xs text-secondary-text">
            看多−看空差 = 看多（Buy/Overweight）评级的平均 alpha 减去看空（Sell/Underweight）评级的平均 alpha，单位百分点，± 为标准误。
            差值显著大于 0 才说明评级有区分能力；只看命中率会被评级偏斜误导。
            Rank IC = 5 档评级（Buy 2 … Sell −2）与之后 alpha 的秩相关，大于 0 表示评级越高之后越跑赢；
            同一只股票隔周重复研究时窗口重叠、样本不独立，t 值会偏高。
          </p>

          {data.ratingSkew ? (
            <InlineAlert
              variant="warning"
              title="评级偏斜"
              message={`${data.ratingSkew.rating} 占全部评级的 ${percent(data.ratingSkew.share)}。评级集中在一边时，命中率主要反映大盘方向，不代表选股能力。`}
            />
          ) : null}
          {data.samples > 0 && (horizon(20)?.n ?? 0) < data.minSamples ? (
            <InlineAlert
              variant="info"
              message={`20 日窗口已到期的样本少于 ${data.minSamples} 个，下面的数字波动很大，先别据此下结论。`}
            />
          ) : null}

          <div>
            <h3 className="mb-2 text-sm font-semibold text-foreground">评级分布</h3>
            <ul className="flex flex-col gap-1.5" aria-label="评级分布">
              {data.ratingDistribution.map((item) => (
                <li key={item.rating} className="grid grid-cols-[96px_minmax(0,1fr)_72px] items-center gap-3 text-sm">
                  <span><Badge variant={ratingVariant(item.rating)}>{item.rating}</Badge></span>
                  <span
                    className="block h-3 rounded-r bg-cyan/60"
                    style={{ width: `${Math.max(2, (item.count / maxCount) * 100)}%` }}
                    title={`${item.rating}：${item.count} 份`}
                  />
                  <span className="text-right text-secondary-text">
                    {item.count}{ratedTotal && item.rating !== 'unknown' ? `（${percent(item.count / ratedTotal)}）` : ''}
                  </span>
                </li>
              ))}
            </ul>
          </div>

          <div className="flex flex-col gap-3">
            {data.horizons.map((h) => (
              <HorizonTable key={h.days} horizon={h} />
            ))}
          </div>

          <div className="overflow-x-auto rounded-xl border border-border/60">
            <table className="min-w-full divide-y divide-border/70 text-sm">
              <caption className="px-3 py-2 text-left text-sm font-medium text-foreground">
                基线对照（同一批样本）
                <span className="ml-2 text-xs font-normal text-secondary-text">
                  动量：研究日前 12 个月涨幅（剔除最近 1 个月）为正看多；共识：分析师净看多比例 ≥ 50% 看多、≤ 0 看空
                </span>
              </caption>
              <thead className="bg-surface-2/70 text-left text-xs text-secondary-text">
                <tr>
                  <th className={TH}>窗口</th>
                  <th className={`${TH} text-right`}>TradingAgents</th>
                  {(Object.keys(BASELINE_LABELS) as BaselineName[]).map((name) => (
                    <th key={name} className={`${TH} text-right`}>{BASELINE_LABELS[name]}</th>
                  ))}
                  {(Object.keys(BASELINE_LABELS) as BaselineName[]).map((name) => (
                    <th key={`${name}-agree`} className={`${TH} text-right`}>与{BASELINE_LABELS[name]}方向一致</th>
                  ))}
                  <th className={`${TH} text-right`}>TradingAgents Rank IC</th>
                  {(Object.keys(BASELINE_LABELS) as BaselineName[]).map((name) => (
                    <th key={`${name}-ic`} className={`${TH} text-right`}>{BASELINE_LABELS[name]} Rank IC</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-border/50">
                {data.horizons.map((h) => (
                  <tr key={h.days} className="hover:bg-hover/60">
                    <td className={`${TD} text-foreground`}>{h.days} 日</td>
                    <td className={`${TD} text-right font-medium text-foreground`}>{spreadText(h.spread)}</td>
                    {(Object.keys(BASELINE_LABELS) as BaselineName[]).map((name) => (
                      <td key={name} className={`${TD} text-right text-foreground`}>{spreadText(h.baselines[name]?.spread ?? null)}</td>
                    ))}
                    {(Object.keys(BASELINE_LABELS) as BaselineName[]).map((name) => (
                      <td key={`${name}-agree`} className={`${TD} text-right text-secondary-text`}>
                        {h.baselines[name]?.agreementN
                          ? `${percent(h.baselines[name].agreement)}（${h.baselines[name].agreementN}）`
                          : '—'}
                      </td>
                    ))}
                    <td className={`${TD} text-right font-medium text-foreground`}>{icText(h.rankIc)}</td>
                    {(Object.keys(BASELINE_LABELS) as BaselineName[]).map((name) => (
                      <td key={`${name}-ic`} className={`${TD} text-right text-foreground`}>{icText(h.baselines[name]?.rankIc)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="overflow-x-auto rounded-xl border border-border/60">
            <table className="min-w-full divide-y divide-border/70 text-sm">
              <caption className="px-3 py-2 text-left text-sm font-medium text-foreground">逐份报告</caption>
              <thead className="bg-surface-2/70 text-left text-xs text-secondary-text">
                <tr>
                  <th className={TH}>研究日</th>
                  <th className={TH}>代码</th>
                  <th className={TH}>评级</th>
                  <th className={TH}>来源</th>
                  {data.horizons.map((h) => (
                    <th key={h.days} className={`${TH} text-right`}>{h.days} 日 alpha</th>
                  ))}
                  <th className={`${TH} text-right`}>板块</th>
                  {(Object.keys(BASELINE_LABELS) as BaselineName[]).map((name) => (
                    <th key={name} className={`${TH} text-right`}>{BASELINE_LABELS[name]}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-border/50">
                {data.reports.length === 0 ? (
                  <tr>
                    <td colSpan={7 + data.horizons.length} className="px-3 py-4 text-center text-secondary-text">暂无报告</td>
                  </tr>
                ) : (
                  data.reports.map((row) => (
                    <tr key={row.reportId} className="hover:bg-hover/60">
                      <td className={`${TD} text-secondary-text`}>{row.tradeDate}</td>
                      <td className={`${TD} font-medium text-foreground`}>{row.ticker}</td>
                      <td className={TD}><Badge variant={ratingVariant(row.rating)}>{row.rating || '—'}</Badge></td>
                      <td className={`${TD} text-secondary-text`}>{row.source === 'pool' ? '观察池' : '手动'}</td>
                      {data.horizons.map((h) => {
                        const w = row.windows.find((item) => item.days === h.days);
                        return (
                          <td
                            key={h.days}
                            className={`${TD} text-right text-foreground`}
                            title={w?.alphaSectorPct !== null && w?.alphaSectorPct !== undefined
                              ? `相对 ${row.sectorBenchmark ?? '板块 ETF'}：${signed(w.alphaSectorPct)}`
                              : undefined}
                          >
                            {w ? signed(w.alphaPct) : <span className="text-secondary-text">未到期</span>}
                          </td>
                        );
                      })}
                      <td className={`${TD} text-right text-secondary-text`}>{row.sectorBenchmark ?? '—'}</td>
                      {(Object.keys(BASELINE_LABELS) as BaselineName[]).map((name) => (
                        <td key={name} className={`${TD} text-right text-secondary-text`}>
                          {row.baselines[name] ? DIRECTION_LABELS[row.baselines[name] as Exclude<BaselineDirection, null>] : '—'}
                        </td>
                      ))}
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      ) : loading ? (
        <p className="py-6 text-center text-sm text-secondary-text">加载中…</p>
      ) : null}
    </Card>
  );
};
