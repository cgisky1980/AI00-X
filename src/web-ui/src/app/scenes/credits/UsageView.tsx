/**
 * UsageView — 积分消耗页（积分中心首页）。
 *
 * 两个口径并列，绝不合并成「总用量」：
 * - 本地推理：本机 RWKV/pool 推理的 token 数（客户端 ledger，含估算，不扣积分）
 * - 远端消费：经 Ai00-X 云端计费的调用所扣积分（服务端账单，真实扣费）
 *
 * 数据（远端一律只读服务端字段，客户端不做分桶外的任何推算）：
 * - 远端积分/趋势/模型占比：GET /me/ai/usage（服务端账本日桶 + 按模型聚合）
 * - 最近记录/待结清：GET /me/billing/ledger（服务端分页明细 + 全量汇总）
 * - 本地 token：`ai_usage_query`（客户端 ledger，近 30 日）
 * 视觉纪律（新东方极简）：墨阶 token 表面、黛青唯一交互色（折线/占比条）、
 * 数字一律 .ds-data（mono + tabular-nums）、零硬编码色值/px 间距。
 * 口径纪律：只展示积分与 token 数，严禁积分↔人民币换算、严禁 token→积分换算。
 */

import React, { useEffect, useMemo, useState } from 'react';
import { CalendarCheck, RefreshCw } from 'lucide-react';
import { Button, Skeleton } from '@/component-library';
import {
  listMyLedger,
  type BillingEntry,
  type MyLedgerResponse,
} from '@/infrastructure/api/service-api/BillingApi';
import {
  fetchServerUsage,
  queryLocalUsage,
  type LocalUsage,
  type ServerUsage,
} from '@/tools/todo/ai/usageApi';
import { useI18n } from '@/infrastructure/i18n';
import { useCreditsStore } from './creditsStore';
import CreditsDrawModal from './CreditsDrawModal';
import './UsageView.scss';

/** 服务端聚合窗口（天数）；今日/本月/近 N 日均取自该窗口的日桶 */
const USAGE_WINDOW_DAYS = 30;

/** 最近记录条数（服务端分页上限 200，这里只需最近若干条） */
const RECENT_LIMIT = 20;

/** 本地日期键（YYYY-MM-DD） */
function dayKeyOf(d: Date): string {
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
}

/** "MM-DD" 短日期 */
function shortDate(day: string): string {
  return day.slice(5).replace('-', '/');
}

/** "HH:mm" 短时间 */
function shortTime(iso: string): string {
  return iso.slice(11, 16);
}

/** 积分：千分位 + 最多两位小数 */
function fmtCredits(n: number): string {
  return n.toLocaleString('en-US', { maximumFractionDigits: 2 });
}

/** 扣减积分：固定两位小数（口径：精确到 0.01） */
function fmtCost(n: number): string {
  return n.toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

type Translate = (key: string, options?: Record<string, unknown>) => string;

/** 到期日展示 */
function expiryLabel(
  iso: string | null | undefined,
  fallback: string,
  t: Translate
): string {
  return iso ? t('usage.balance.expiry.date', { date: iso.slice(0, 10) }) : fallback;
}

/** 最近消耗：标注本次扣除的积分类型（旧数据回退到套餐/充值口径） */
function creditTypeLabel(entry: BillingEntry, t: Translate): string {
  const reward = entry.deducted_reward ?? 0;
  const plan = entry.deducted_plan ?? 0;
  const recharge = entry.deducted_recharge ?? 0;
  if (reward + plan + recharge > 0) {
    const labels: string[] = [];
    if (reward > 0) labels.push(t('usage.creditType.reward'));
    if (plan > 0) labels.push(t('usage.creditType.member'));
    if (recharge > 0) labels.push(t('usage.creditType.permanent'));
    return labels.join(' + ');
  }
  if (entry.deducted_from_recharge > 0) return t('usage.creditType.permanent');
  if (entry.deducted_from_subscription > 0) return t('usage.creditType.memberReward');
  return '—';
}

const RANGE_DAYS = { 7: 7, 30: 30 } as const;
type RangeKey = keyof typeof RANGE_DAYS;

const WEEKDAY_KEYS = [
  'usage.weekdays.mon',
  'usage.weekdays.tue',
  'usage.weekdays.wed',
  'usage.weekdays.thu',
  'usage.weekdays.fri',
  'usage.weekdays.sat',
  'usage.weekdays.sun',
];

function pad2(n: number): string {
  return String(n).padStart(2, '0');
}

/** 纯 SVG 消耗趋势折线（黛青描边 + 淡充填，mono 坐标） */
const UsageTrendChart: React.FC<{
  series: { day: string; cost: number }[];
  ariaLabel: string;
}> = ({ series, ariaLabel }) => {
  const W = 600;
  const H = 160;
  const PAD_X = 8;
  const PAD_TOP = 12;
  const PAD_BOTTOM = 22;
  const max = Math.max(...series.map(p => p.cost), 1);
  const stepX = (W - PAD_X * 2) / Math.max(series.length - 1, 1);
  const points = series.map((p, i) => {
    const x = PAD_X + i * stepX;
    const y = PAD_TOP + (1 - p.cost / max) * (H - PAD_TOP - PAD_BOTTOM);
    return { ...p, x, y };
  });
  const linePath = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
  const areaPath = `${linePath} L${points[points.length - 1].x.toFixed(1)},${H - PAD_BOTTOM} L${points[0].x.toFixed(1)},${H - PAD_BOTTOM} Z`;
  // X 轴标签最多取 6 个均匀样点（HTML 层渲染，避免 SVG 拉伸变形）
  const labelCount = Math.min(6, series.length);
  const labelIdx = new Set(
    Array.from({ length: labelCount }, (_, i) =>
      Math.round((i * (series.length - 1)) / Math.max(labelCount - 1, 1))
    )
  );

  return (
    <div className="ai00-x-credits-usage__chart-wrap">
      <svg
        className="ai00-x-credits-usage__chart"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={ariaLabel}
        preserveAspectRatio="none"
      >
        <path className="ai00-x-credits-usage__chart-area" d={areaPath} />
        <path className="ai00-x-credits-usage__chart-line" d={linePath} />
      </svg>
      <div className="ai00-x-credits-usage__chart-labels" aria-hidden>
        {series.map((p, i) =>
          labelIdx.has(i) ? (
            <span
              key={p.day}
              className="ai00-x-credits-usage__chart-label"
              style={{
                position: 'absolute',
                left: `${((PAD_X + i * stepX) / W) * 100}%`,
                transform: i === 0 ? 'none' : i === series.length - 1 ? 'translateX(-100%)' : 'translateX(-50%)',
              }}
            >
              {shortDate(p.day)}
            </span>
          ) : null
        )}
      </div>
    </div>
  );
};

const UsageView: React.FC = () => {
  const { t, formatNumber } = useI18n('scenes/credits');
  const {
    summary,
    signinStatus,
    loadingSummary,
    loadingSignin,
    loadSummary,
    loadSignin,
  } = useCreditsStore();
  const [serverUsage, setServerUsage] = useState<ServerUsage | null>(null);
  const [ledger, setLedger] = useState<MyLedgerResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadFailed, setLoadFailed] = useState(false);
  const [localUsage, setLocalUsage] = useState<LocalUsage | null>(null);
  const [range, setRange] = useState<RangeKey>(7);
  const [drawOpen, setDrawOpen] = useState(false);

  const load = React.useCallback(async () => {
    setLoading(true);
    setLoadFailed(false);
    // 汇总走服务端账本（全量聚合，不受分页上限影响）；明细只取最近若干条
    const [usage, myLedger] = await Promise.all([
      fetchServerUsage(USAGE_WINDOW_DAYS),
      listMyLedger(RECENT_LIMIT, 0).catch(() => null),
    ]);
    setServerUsage(usage);
    setLedger(myLedger);
    setLoadFailed(usage === null);
    setLoading(false);
  }, []);

  /** 本地 ledger 独立加载：远端账单失败（未登录/断网）不影响本地 token 呈现。 */
  const loadLocal = React.useCallback(async () => {
    try {
      setLocalUsage(await queryLocalUsage(30));
    } catch {
      setLocalUsage(null);
    }
  }, []);

  useEffect(() => {
    loadSummary();
    loadSignin();
    void load();
    void loadLocal();
  }, [load, loadSummary, loadSignin, loadLocal]);

  const todaySigned = signinStatus?.today_signed ?? false;
  /** 会员走 plan_return（签到有奖）；免费走 free_reward（每日签到，仅指定模型）。 */
  const isPlanDraw = signinStatus?.source === 'plan_return';
  const todayMin = signinStatus?.today_min_credits;
  const todayMax = signinStatus?.today_max_credits;
  const rangeText =
    todayMin != null && todayMax != null ? `${todayMin}–${todayMax}` : null;

  // 本月签到日历数据
  const calendar = useMemo(() => {
    const now = new Date();
    const year = now.getFullYear();
    const month = now.getMonth(); // 0-based
    const daysInMonth = new Date(year, month + 1, 0).getDate();
    // 周一起始的偏移
    const firstWeekday = (new Date(year, month, 1).getDay() + 6) % 7;
    const signedSet = new Set((signinStatus?.signed_dates ?? []).map(d => d.slice(0, 10)));
    const cells: { day: number; dateStr: string; signed: boolean; isToday: boolean }[] = [];
    for (let day = 1; day <= daysInMonth; day++) {
      const dateStr = `${year}-${pad2(month + 1)}-${pad2(day)}`;
      cells.push({
        day,
        dateStr,
        signed: signedSet.has(dateStr),
        isToday: day === now.getDate(),
      });
    }
    return { leadingBlanks: firstWeekday, cells };
  }, [signinStatus?.signed_dates]);

  // ── 统计口径：全部取自服务端账本日桶/模型聚合，客户端只按日桶筛选与补零 ────
  const stats = useMemo(() => {
    const now = new Date();
    const todayKey = dayKeyOf(now);
    const monthPrefix = todayKey.slice(0, 7);

    // 服务端日桶（日期已按调用方时区折算）
    const perDay = new Map<string, number>();
    for (const d of serverUsage?.days ?? []) {
      perDay.set(d.date, d.credits);
    }

    const todayCost = perDay.get(todayKey) ?? 0;
    let monthCost = 0;
    for (const [day, cost] of perDay) {
      if (day.startsWith(monthPrefix)) monthCost += cost;
    }

    // 趋势序列：近 range 日（服务端日桶，无消耗的日补 0，仅补零不推算）
    const series: { day: string; cost: number }[] = [];
    for (let i = RANGE_DAYS[range] - 1; i >= 0; i--) {
      const d = new Date(now);
      d.setDate(d.getDate() - i);
      const key = dayKeyOf(d);
      series.push({ day: key, cost: perDay.get(key) ?? 0 });
    }

    // 模型聚合：服务端 byModel（credits 降序）；只展示积分与调用次数
    const models = (serverUsage?.byModel ?? []).map(m => ({
      model: m.model,
      cost: m.credits,
      calls: m.calls,
    }));
    const modelTotal = models.reduce((s, m) => s + m.cost, 0);

    // 最近记录：服务端已按时间倒序返回，取前 8 条（不参与任何汇总）
    const recent = (ledger?.items ?? []).slice(0, 8);

    return {
      todayCost,
      monthCost,
      series,
      models,
      modelTotal,
      recent,
      hasRemoteData: (serverUsage?.totals.calls ?? 0) > 0 || (serverUsage?.totals.credits ?? 0) > 0,
    };
  }, [serverUsage, ledger, range]);

  const hasData = !loading && !loadFailed && stats.hasRemoteData;
  const pendingCredits = ledger?.summary?.pending_credits ?? 0;
  const chargedCredits = ledger?.summary?.charged_credits ?? 0;
  const ledgerTotal = ledger?.total ?? 0;

  const nextReset = summary?.next_reset_at ? summary.next_reset_at.slice(0, 10) : null;
  const memberCredits = summary?.plan_remaining ?? 0;
  const permanentCredits = summary?.recharge_remaining ?? 0;
  const rewardCredits = summary?.reward_remaining ?? 0;
  const totalCredits = summary?.total ?? 0;
  const planLabel = summary?.plan_tier
    ? t(`plan.${summary.plan_tier}`, {
        defaultValue: summary.plan_display_name ?? summary.plan_tier,
      })
    : t('plan.free');

  return (
    <div className="ai00-x-credits-usage">
      {/* 会员签到有奖 / 免费每日签到（按接口 source 切换） */}
      <section
        className="ai00-x-credits-usage__signin"
        aria-label={t(isPlanDraw ? 'usage.signin.ariaPlan' : 'usage.signin.ariaFree')}
      >
        <div className="ai00-x-credits-usage__signin-info">
          <h3 className="ai00-x-credits-usage__signin-title">
            <CalendarCheck size={16} aria-hidden />
            {t(isPlanDraw ? 'usage.signin.titlePlan' : 'usage.signin.titleFree')}
          </h3>
          <p className="ai00-x-credits-usage__signin-desc">
            {isPlanDraw
              ? todaySigned
                ? t('usage.signin.descPlanSigned')
                : t('usage.signin.descPlanUnsigned', { range: rangeText ?? '—' })
              : todaySigned
                ? t('usage.signin.descFreeSigned')
                : t('usage.signin.descFreeUnsigned', { range: rangeText ?? '—' })}
          </p>
          <Button
            variant="primary"
            size="small"
            onClick={() => setDrawOpen(true)}
            disabled={todaySigned}
          >
            {todaySigned
              ? isPlanDraw
                ? t('usage.signin.buttonPlanSigned')
                : t('usage.signin.buttonFreeSigned')
              : isPlanDraw
                ? t('usage.signin.buttonPlanUnsigned')
                : t('usage.signin.buttonFreeUnsigned')}
          </Button>
        </div>
        <div
          className="ai00-x-credits-usage__signin-calendar"
          aria-label={t('usage.signin.calendarLabel')}
        >
          <div className="ai00-x-credits-usage__signin-grid">
            {WEEKDAY_KEYS.map(key => (
              <span key={key} className="ai00-x-credits-usage__signin-weekday">{t(key)}</span>
            ))}
            {Array.from({ length: calendar.leadingBlanks }, (_, i) => (
              <span key={`blank-${i}`} />
            ))}
            {calendar.cells.map(cell => (
              <span
                key={cell.dateStr}
                className={[
                  'ai00-x-credits-usage__signin-day ds-data',
                  cell.signed && 'ai00-x-credits-usage__signin-day--signed',
                  cell.isToday && 'ai00-x-credits-usage__signin-day--today',
                ].filter(Boolean).join(' ')}
                title={
                  cell.signed
                    ? t('usage.signin.daySigned', { date: cell.dateStr })
                    : cell.dateStr
                }
              >
                {cell.day}
              </span>
            ))}
          </div>
          {loadingSignin && !signinStatus && (
            <Skeleton style={{ height: 'var(--size-gap-7)', marginTop: 'var(--size-gap-2)' }} />
          )}
        </div>
      </section>

      {/* 当前积分：三类积分 + 各自过期时间 */}
      <section
        className="ai00-x-credits-usage__balance"
        aria-label={t('usage.balance.aria')}
      >
        <header className="ai00-x-credits-usage__balance-head">
          <span className="ai00-x-credits-usage__balance-label">
            {t('usage.balance.label')}
          </span>
          {loadingSummary && !summary ? (
            <Skeleton style={{ width: '160px', height: '32px' }} />
          ) : (
            <span className="ai00-x-credits-usage__balance-value ds-data">
              {fmtCredits(totalCredits)}
            </span>
          )}
          <span className="ai00-x-credits-usage__balance-plan">
            {planLabel}
            {nextReset ? ` · ${t('usage.balance.memberUntil', { date: nextReset })}` : ''}
          </span>
        </header>

        <table className="ai00-x-credits-usage__balance-table">
          <thead>
            <tr>
              <th scope="col">{t('usage.balance.table.order')}</th>
              <th scope="col">{t('usage.balance.table.type')}</th>
              <th scope="col">{t('usage.balance.table.balance')}</th>
              <th scope="col">{t('usage.balance.table.expiry')}</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <span className="ai00-x-credits-usage__balance-order ds-data">1</span>
              </td>
              <th scope="row">{t('usage.balance.type.reward')}</th>
              <td className="ds-data">{fmtCredits(rewardCredits)}</td>
              <td>
                {expiryLabel(
                  summary?.reward_expires_at,
                  t('usage.balance.expiry.reward'),
                  t
                )}
              </td>
            </tr>
            <tr>
              <td>
                <span className="ai00-x-credits-usage__balance-order ds-data">2</span>
              </td>
              <th scope="row">{t('usage.balance.type.member')}</th>
              <td className="ds-data">{fmtCredits(memberCredits)}</td>
              <td>
                {expiryLabel(
                  summary?.plan_expires_at,
                  t('usage.balance.expiry.member'),
                  t
                )}
              </td>
            </tr>
            <tr>
              <td>
                <span className="ai00-x-credits-usage__balance-order ds-data">3</span>
              </td>
              <th scope="row">{t('usage.balance.type.permanent')}</th>
              <td className="ds-data">{fmtCredits(permanentCredits)}</td>
              <td>{t('usage.balance.expiry.permanent')}</td>
            </tr>
          </tbody>
        </table>

        <p className="ai00-x-credits-usage__balance-note">{t('usage.balance.note')}</p>
      </section>

      {/* 顶部统计条：本地推理 token 与远端积分并列，不做合并总量 */}
      <section
        className="ai00-x-credits-usage__stats"
        aria-label={t('usage.stats.aria')}
      >
        <div className="ai00-x-credits-usage__stat">
          <span className="ai00-x-credits-usage__stat-value ds-data">
            {loadFailed ? '—' : fmtCredits(stats.monthCost)}
          </span>
          <span className="ai00-x-credits-usage__stat-label">
            {t('usage.stats.monthLabel')}
          </span>
          <span className="ai00-x-credits-usage__stat-note">
            {loadFailed ? t('usage.stats.loginSync') : t('usage.stats.monthNote')}
          </span>
        </div>
        <div className="ai00-x-credits-usage__stat">
          <span className="ai00-x-credits-usage__stat-value ds-data">
            {localUsage
              ? formatNumber(localUsage.totals.localTokens, {
                  notation: 'compact',
                  maximumFractionDigits: 1,
                })
              : '—'}
          </span>
          <span className="ai00-x-credits-usage__stat-label">
            {t('usage.stats.localLabel')}
          </span>
          <span className="ai00-x-credits-usage__stat-note">
            {localUsage
              ? t('usage.stats.localNote', { calls: localUsage.totals.localCalls })
              : t('usage.stats.localFailed')}
          </span>
        </div>
        <div className="ai00-x-credits-usage__stat">
          <span className="ai00-x-credits-usage__stat-value ds-data">
            {loadFailed ? '—' : fmtCredits(stats.todayCost)}
          </span>
          <span className="ai00-x-credits-usage__stat-label">
            {t('usage.stats.todayLabel')}
          </span>
          <span className="ai00-x-credits-usage__stat-note">
            {t('usage.stats.todayNote')}
          </span>
        </div>
      </section>

      {/* 每日远端积分消耗趋势（本地推理不产生积分，不混入） */}
      <section
        className="ai00-x-credits-usage__chart-card"
        aria-label={t('usage.chart.aria')}
      >
        <header className="ai00-x-credits-usage__card-head">
          <h3 className="ai00-x-credits-usage__card-title">{t('usage.chart.title')}</h3>
          <div
            className="ai00-x-credits-usage__range"
            role="tablist"
            aria-label={t('usage.chart.rangeLabel')}
          >
            {(Object.keys(RANGE_DAYS) as unknown as string[]).map(key => (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={range === Number(key)}
                className={[
                  'ai00-x-credits-usage__range-btn',
                  range === Number(key) && 'ai00-x-credits-usage__range-btn--active',
                ].filter(Boolean).join(' ')}
                onClick={() => setRange(Number(key) as RangeKey)}
              >
                {t(`usage.chart.range${key}`)}
              </button>
            ))}
          </div>
        </header>
        {loading ? (
          <Skeleton style={{ height: '160px' }} />
        ) : loadFailed ? (
          <div className="ai00-x-credits-usage__failed">
            <p>{t('usage.chart.loadFailed')}</p>
            <Button variant="secondary" size="small" onClick={() => void load()}>
              {t('usage.chart.retry')}
            </Button>
          </div>
        ) : !hasData ? (
          <p className="ai00-x-credits-usage__empty">{t('usage.chart.empty')}</p>
        ) : (
          <UsageTrendChart
            series={stats.series}
            ariaLabel={t('usage.chart.seriesAria', { days: stats.series.length })}
          />
        )}
      </section>

      {hasData && (
        <>
          {/* 模型用量占比 */}
          <section
            className="ai00-x-credits-usage__chart-card"
            aria-label={t('usage.models.aria')}
          >
            <header className="ai00-x-credits-usage__card-head">
              <h3 className="ai00-x-credits-usage__card-title">{t('usage.models.title')}</h3>
              <span className="ai00-x-credits-usage__card-note ds-data">
                {t('usage.models.note', {
                  days: USAGE_WINDOW_DAYS,
                  credits: fmtCredits(stats.modelTotal),
                })}
              </span>
            </header>
            <ul className="ai00-x-credits-usage__models">
              {stats.models.map((m, i) => {
                const pct = stats.modelTotal > 0 ? (m.cost / stats.modelTotal) * 100 : 0;
                return (
                  <li key={m.model} className="ai00-x-credits-usage__model">
                    <div className="ai00-x-credits-usage__model-row">
                      <span className="ai00-x-credits-usage__model-dot" data-rank={Math.min(i, 3)} />
                      <span
                        className="ai00-x-credits-usage__model-name"
                        title={t('usage.models.callsTitle', {
                          model: m.model,
                          calls: m.calls,
                        })}
                      >
                        {m.model}
                      </span>
                      <span className="ai00-x-credits-usage__model-cost ds-data">
                        {t('usage.models.cost', {
                          credits: fmtCredits(m.cost),
                          pct: pct.toFixed(pct < 10 && pct >= 1 ? 1 : 0),
                        })}
                      </span>
                    </div>
                    <div className="ai00-x-credits-usage__model-bar">
                      <span
                        className="ai00-x-credits-usage__model-bar-fill"
                        data-rank={Math.min(i, 3)}
                        style={{ width: `${Math.max(pct, 1.5)}%` }}
                      />
                    </div>
                  </li>
                );
              })}
            </ul>
          </section>

          {/* 最近消耗记录 */}
          <section
            className="ai00-x-credits-usage__chart-card"
            aria-label={t('usage.recent.aria')}
          >
            <header className="ai00-x-credits-usage__card-head">
              <h3 className="ai00-x-credits-usage__card-title">{t('usage.recent.title')}</h3>
              <span className="ai00-x-credits-usage__card-note ds-data">
                {t('usage.recent.charged', { credits: fmtCredits(chargedCredits) })}
                {pendingCredits > 0 &&
                  ` ${t('usage.recent.pending', { credits: fmtCredits(pendingCredits) })}`}
                {ledgerTotal > 0 && ` ${t('usage.recent.total', { count: ledgerTotal })}`}
              </span>
              <Button
                variant="ghost"
                size="small"
                onClick={() => {
                  void load();
                  void loadLocal();
                  loadSummary();
                }}
              >
                <RefreshCw size={13} aria-hidden />
                {t('usage.recent.refresh')}
              </Button>
            </header>
            {stats.recent.length === 0 ? (
              <p className="ai00-x-credits-usage__empty">
                {ledger === null
                  ? t('usage.recent.emptyFailed')
                  : t('usage.recent.empty')}
              </p>
            ) : (
              <>
                <div className="ai00-x-credits-usage__record-head" aria-hidden>
                  <span>{t('usage.recent.col.time')}</span>
                  <span>{t('usage.recent.col.model')}</span>
                  <span>{t('usage.recent.col.type')}</span>
                  <span>{t('usage.recent.col.cost')}</span>
                </div>
                <ul className="ai00-x-credits-usage__records">
                  {stats.recent.map(e => (
                    <li key={e.id} className="ai00-x-credits-usage__record">
                      <span className="ai00-x-credits-usage__record-time ds-data">
                        {shortDate(e.created_at.slice(0, 10))} {shortTime(e.created_at)}
                      </span>
                      <span className="ai00-x-credits-usage__record-model" title={e.model}>
                        <span className="ai00-x-credits-usage__record-model-name">{e.model}</span>
                        {e.status === 'pending' && (
                          <span className="ai00-x-credits-usage__flag ai00-x-credits-usage__flag--pending">
                            {t('usage.recent.flag.pending')}
                          </span>
                        )}
                        {e.is_estimated && (
                          <span className="ai00-x-credits-usage__flag ai00-x-credits-usage__flag--estimated">
                            {t('usage.recent.flag.estimated')}
                          </span>
                        )}
                      </span>
                      <span className="ai00-x-credits-usage__record-source ds-data">
                        {creditTypeLabel(e, t)}
                      </span>
                      <span className="ai00-x-credits-usage__record-cost ds-data">
                        -{fmtCost(e.cost_credits)}
                      </span>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </section>
        </>
      )}

      <CreditsDrawModal
        isOpen={drawOpen}
        onClose={() => setDrawOpen(false)}
        source={isPlanDraw ? 'plan_return' : 'free_reward'}
        min={todayMin ?? 0}
        max={todayMax ?? 0}
        todaySigned={todaySigned}
      />
    </div>
  );
};

export default UsageView;
