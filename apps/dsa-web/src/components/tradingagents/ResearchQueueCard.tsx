import type React from 'react';
import { useEffect, useState } from 'react';
import { Loader2, X } from 'lucide-react';
import type { TradingAgentsQueue } from '../../api/tradingAgents';
import { Badge, Button, Card } from '../common';
import { ratingVariant } from './rating';

function formatElapsed(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return m > 0 ? `${m} 分 ${s} 秒` : `${s} 秒`;
}

function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return undefined;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [active]);
  return now;
}

type Props = {
  queue: TradingAgentsQueue;
  cancelling: string | null;
  onCancel: (taskId: string) => void;
  onOpenReport: (reportId: string) => void;
};

export const ResearchQueueCard: React.FC<Props> = ({ queue, cancelling, onCancel, onOpenReport }) => {
  const running = queue.queue.find((t) => t.status === 'processing');
  const waiting = queue.queue.filter((t) => t.status !== 'processing');
  const now = useNow(Boolean(running));
  const recent = queue.recent.slice(0, 5);

  if (!queue.queue.length && !recent.length) {
    return null;
  }

  return (
    <Card padding="md">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-semibold text-foreground">研究队列</h2>
        <span className="text-xs text-secondary-text">
          同一时间只跑一只，按提交顺序执行；最多排 {queue.maxQueued} 个，服务重启会清空排队
        </span>
      </div>
      <ul className="flex flex-col divide-y divide-border/50">
        {running ? (
          <li className="flex items-center gap-3 py-2">
            <Loader2 className="h-4 w-4 shrink-0 animate-spin text-cyan" />
            <span className="w-16 text-sm font-medium text-foreground">{running.stockCode}</span>
            <span className="min-w-0 flex-1 truncate text-xs text-secondary-text">{running.message || '研究进行中'}</span>
            <span className="text-xs text-secondary-text">
              {running.startedAt ? `已用时 ${formatElapsed(Math.max(0, Math.floor((now - new Date(running.startedAt).getTime()) / 1000)))}` : ''}
            </span>
          </li>
        ) : null}
        {waiting.map((task, index) => (
          <li key={task.taskId} className="flex items-center gap-3 py-2">
            <span className="w-4 text-center text-xs text-secondary-text">{index + 1}</span>
            <span className="w-16 text-sm font-medium text-foreground">{task.stockCode}</span>
            <span className="min-w-0 flex-1 truncate text-xs text-secondary-text">排队中</span>
            <Button
              variant="ghost"
              size="xsm"
              onClick={() => onCancel(task.taskId)}
              disabled={cancelling === task.taskId}
              aria-label={`取消 ${task.stockCode}`}
            >
              <X className="h-3.5 w-3.5" /> 取消
            </Button>
          </li>
        ))}
        {recent.map((task) => (
          <li key={task.taskId} className="flex items-center gap-3 py-2">
            <span className="w-4" />
            <span className="w-16 text-sm text-foreground">{task.stockCode}</span>
            {task.status === 'completed' ? (
              <>
                <Badge variant={ratingVariant(task.rating)}>{task.rating || '—'}</Badge>
                <span className="min-w-0 flex-1" />
                {task.reportId ? (
                  <Button variant="ghost" size="xsm" onClick={() => onOpenReport(task.reportId as string)}>
                    查看报告
                  </Button>
                ) : null}
              </>
            ) : (
              <span className="min-w-0 flex-1 truncate text-xs text-secondary-text">
                {task.status === 'cancelled' ? '已取消' : `失败：${task.error || task.message || '未知原因'}`}
              </span>
            )}
          </li>
        ))}
      </ul>
    </Card>
  );
};
