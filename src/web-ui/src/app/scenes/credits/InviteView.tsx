/**
 * InviteView — 邀请好友页（积分中心页签）。
 *
 * 契约：参考/邀请码机制-实施方案设计.md v3.0（统一邀请码 + 持续积分奖励）
 * - 我的邀请码：按名额生成一次性邀请码，列表可见、可复制、可撤销
 * - 邀请奖励：本月已入账 / 可用奖励积分（带到期日）/ 累计已入账（实时入账）
 * - 邀请规则 + 邀请记录
 * - 不提供会员打折券（支付与用券链路未接入，后端能力保留但不露出）
 *
 * 口径纪律：
 * - 用户可见文案统一「邀请奖励 / 奖励积分」，禁用「分红/分成/佣金/返利」。
 * - 积分只以积分数字展示，严禁出现积分↔人民币换算率。
 *
 * 文案：全部走 `scenes/credits` i18n 命名空间。
 */

import React, { useCallback, useEffect, useState } from 'react';
import { Coins, Gift, Link2, Users } from 'lucide-react';
import { Button, Tag, toast, toastSuccess, Skeleton } from '@/component-library';
import { useI18n } from '@/infrastructure/i18n';
import { createLogger } from '@/shared/utils/logger';
import './InviteView.scss';
import {
  createInviteCode,
  getInviteSummary,
  listInviteCodes,
  listInvitees,
  revokeInviteCode,
  type InviteCodeEntry,
  type InviteCodeStatus,
  type InviteeEntry,
  type InviteQuota,
  type InviteSummary,
} from '@/infrastructure/api/service-api/InviteApi';

const log = createLogger('InviteView');

/** 事件埋点（invite_* 事件族，用于 k 系数与转化分析） */
function track(event: string, data?: Record<string, unknown>): void {
  log.info(`invite_telemetry ${event}`, data);
}

function fmtDate(iso: string | null | undefined): string {
  return iso ? iso.slice(0, 10) : '';
}

/** 邀请码状态 → 展示 */
const CODE_STATUS_META: Record<
  InviteCodeStatus,
  { key: string; color: 'green' | 'blue' | 'gray' | 'yellow' | 'red' }
> = {
  available: { key: 'invite.codeStatus.available', color: 'green' },
  using: { key: 'invite.codeStatus.using', color: 'blue' },
  used: { key: 'invite.codeStatus.used', color: 'gray' },
  expired: { key: 'invite.codeStatus.expired', color: 'yellow' },
  revoked: { key: 'invite.codeStatus.revoked', color: 'red' },
};

/** 邀请状态 → 展示 */
const INVITEE_STATUS_META: Record<
  InviteeEntry['status'],
  { key: string; color: 'green' | 'gray' }
> = {
  pending: { key: 'invite.status.pending', color: 'gray' },
  activated: { key: 'invite.status.activated', color: 'green' },
};

const InviteView: React.FC = () => {
  const { t } = useI18n('scenes/credits');
  const [summary, setSummary] = useState<InviteSummary | null>(null);
  const [quota, setQuota] = useState<InviteQuota | null>(null);
  const [codeCost, setCodeCost] = useState(0);
  const [codes, setCodes] = useState<InviteCodeEntry[]>([]);
  const [invitees, setInvitees] = useState<InviteeEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadFailed, setLoadFailed] = useState(false);
  const [creating, setCreating] = useState(false);
  const [revokingId, setRevokingId] = useState<number | null>(null);
  const [rulesOpen, setRulesOpen] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setLoadFailed(false);
    const [summaryRes, codesRes, listRes] = await Promise.allSettled([
      getInviteSummary(),
      listInviteCodes(),
      listInvitees(),
    ]);
    if (summaryRes.status === 'fulfilled') {
      setSummary(summaryRes.value);
      setQuota(summaryRes.value.quota);
      setCodeCost(summaryRes.value.code_cost_credits ?? 0);
    } else if (codesRes.status === 'fulfilled') {
      setQuota(codesRes.value.quota);
      setCodeCost(codesRes.value.code_cost_credits ?? 0);
    }
    if (codesRes.status === 'fulfilled') setCodes(codesRes.value.items ?? []);
    if (listRes.status === 'fulfilled') setInvitees(listRes.value.items ?? []);
    const allRejected =
      summaryRes.status === 'rejected' &&
      codesRes.status === 'rejected' &&
      listRes.status === 'rejected';
    setLoadFailed(allRejected);
    setLoading(false);
    if (allRejected) {
      log.warn('invite api unavailable (server not deployed?)');
    }
  }, []);

  useEffect(() => {
    track('invite_center_view');
    void load();
  }, [load]);

  const left = quota?.left ?? 0;
  const noQuota = !loading && !loadFailed && left <= 0;

  /** 复制分享文案（朱砂 CTA 只在生成按钮，复制用次级按钮） */
  const handleCopy = useCallback(
    async (entry: InviteCodeEntry) => {
      track('invite_copy', { code_id: entry.id });
      const text = t('invite.codes.copyText', {
        code: entry.code,
        url: entry.share_url,
      });
      try {
        await navigator.clipboard.writeText(text);
        toastSuccess(t('invite.codes.copySuccess'), {
          description: t('invite.codes.copySuccessDesc'),
        });
      } catch {
        toast(t('invite.codes.copyFailed'), { variant: 'error' });
      }
    },
    [t]
  );

  const handleGenerate = useCallback(async () => {
    setCreating(true);
    try {
      const payload = await createInviteCode();
      setCodes(prev => [payload.code, ...prev]);
      setQuota(payload.quota);
      track('invite_code_generate');
      toastSuccess(t('invite.codes.generateSuccess'));
    } catch (err) {
      const message = err instanceof Error ? err.message : '';
      toast(
        message.includes('insufficient credits')
          ? t('invite.codes.insufficientCredits')
          : message || t('invite.codes.generateFailed'),
        { variant: 'error' }
      );
    } finally {
      setCreating(false);
    }
  }, [t]);

  const handleRevoke = useCallback(
    async (entry: InviteCodeEntry) => {
      if (!window.confirm(t('invite.codes.revokeConfirm'))) return;
      setRevokingId(entry.id);
      try {
        const payload = await revokeInviteCode(entry.id);
        setCodes(prev =>
          prev.map(item => (item.id === entry.id ? { ...item, status: 'revoked' } : item))
        );
        setQuota(payload.quota);
        track('invite_code_revoke', { code_id: entry.id });
        toastSuccess(t('invite.codes.revokeSuccess'));
      } catch (err) {
        toast(err instanceof Error ? err.message : t('invite.codes.revokeFailed'), {
          variant: 'error',
        });
      } finally {
        setRevokingId(null);
      }
    },
    [t]
  );

  return (
    <div className="ai00-x-credits-invite">
      {/* 我的邀请码（唯一朱砂 CTA = 生成） */}
      <section className="ai00-x-credits-invite__codes" aria-label={t('invite.aria.codes')}>
        <header className="ai00-x-credits-invite__section-head">
          <Gift size={16} aria-hidden />
          <h4>{t('invite.codes.title')}</h4>
          {!loading && !loadFailed && (
            <span className="ai00-x-credits-invite__section-note">
              {t('invite.codes.left', { left })}
            </span>
          )}
        </header>

        {loading ? (
          <Skeleton style={{ height: 'var(--size-gap-13)' }} />
        ) : loadFailed ? (
          <p className="ai00-x-credits-invite__empty">{t('invite.codes.loadFailed')}</p>
        ) : (
          <>
            <div className="ai00-x-credits-invite__quota-row">
              <p className="ai00-x-credits-invite__quota-note">
                {quota
                  ? t('invite.codes.quotaNote', {
                      total: quota.total,
                      base: quota.base,
                      unlocked: quota.unlocked,
                      refunded: quota.refunded,
                    })
                  : ''}
              </p>
              <Button
                variant="primary"
                size="small"
                disabled={creating || left <= 0}
                onClick={() => void handleGenerate()}
                className="ai00-x-credits-invite__generate"
              >
                <Gift size={14} />
                {creating
                  ? t('invite.codes.generating')
                  : codeCost > 0
                    ? t('invite.codes.generateWithCost', { cost: codeCost })
                    : t('invite.codes.generate')}
              </Button>
            </div>
            {codeCost > 0 && (
              <p className="ai00-x-credits-invite__cost-note">
                {t('invite.codes.costNote', { cost: codeCost })}
              </p>
            )}
            {noQuota && (
              <p className="ai00-x-credits-invite__quota-empty">
                {t('invite.codes.quotaEmpty')}
              </p>
            )}

            {codes.length === 0 ? (
              <p className="ai00-x-credits-invite__empty">{t('invite.codes.empty')}</p>
            ) : (
              <ul className="ai00-x-credits-invite__code-list">
                {codes.map(entry => {
                  const meta = CODE_STATUS_META[entry.status];
                  const canRevoke = entry.status === 'available';
                  return (
                    <li key={entry.id} className="ai00-x-credits-invite__code-row">
                      <span className="ai00-x-credits-invite__code ds-data">{entry.code}</span>
                      <Tag color={meta.color}>{t(meta.key)}</Tag>
                      <span className="ai00-x-credits-invite__code-expiry">
                        {entry.expires_at
                          ? t('invite.codes.expiresAt', { date: fmtDate(entry.expires_at) })
                          : t('invite.codes.expiresNever')}
                      </span>
                      {entry.status === 'used' && entry.used_by_nickname_masked && (
                        <span className="ai00-x-credits-invite__code-used">
                          {t('invite.codes.usedBy', {
                            name: entry.used_by_nickname_masked,
                            date: fmtDate(entry.used_at),
                          })}
                        </span>
                      )}
                      <span className="ai00-x-credits-invite__code-actions">
                        {(entry.status === 'available' || entry.status === 'using') && (
                          <Button
                            variant="secondary"
                            size="small"
                            onClick={() => void handleCopy(entry)}
                          >
                            <Link2 size={14} />
                            {t('invite.codes.copy')}
                          </Button>
                        )}
                        {canRevoke && (
                          <Button
                            variant="secondary"
                            size="small"
                            disabled={revokingId === entry.id}
                            onClick={() => void handleRevoke(entry)}
                          >
                            {revokingId === entry.id
                              ? t('invite.codes.revoking')
                              : t('invite.codes.revoke')}
                          </Button>
                        )}
                      </span>
                    </li>
                  );
                })}
              </ul>
            )}
          </>
        )}
      </section>

      {/* 邀请奖励：本月已入账 / 可用 / 累计 */}
      <section className="ai00-x-credits-invite__rewards" aria-label={t('invite.aria.rewards')}>
        <header className="ai00-x-credits-invite__section-head">
          <Coins size={16} aria-hidden />
          <h4>{t('invite.rewards.title')}</h4>
        </header>
        {loading ? (
          <Skeleton style={{ height: 'var(--size-gap-13)' }} />
        ) : loadFailed ? (
          <p className="ai00-x-credits-invite__empty">{t('invite.codes.loadFailed')}</p>
        ) : (
          <>
            <div className="ai00-x-credits-invite__stats">
              <div className="ai00-x-credits-invite__stat ai00-x-credits-invite__stat--accrued">
                <span className="ai00-x-credits-invite__stat-label">
                  {t('invite.rewards.month')}
                </span>
                <span className="ai00-x-credits-invite__stat-value ds-data">
                  {summary ? (summary.month_paid ?? 0) : '—'}
                </span>
                <span className="ai00-x-credits-invite__stat-note">
                  {t('invite.rewards.monthNote')}
                </span>
              </div>
              <div className="ai00-x-credits-invite__stat">
                <span className="ai00-x-credits-invite__stat-label">
                  {t('invite.rewards.available')}
                </span>
                <span className="ai00-x-credits-invite__stat-value ds-data">
                  {summary ? (summary.reward_available ?? 0) : '—'}
                </span>
                <span className="ai00-x-credits-invite__stat-note">
                  {!summary || (summary.reward_available ?? 0) <= 0
                    ? t('invite.rewards.availableNone')
                    : `${
                        summary.reward_expires_at
                          ? t('invite.rewards.availableNote', {
                              date: fmtDate(summary.reward_expires_at),
                            })
                          : t('invite.rewards.availableNoExpiry')
                      } · ${t('invite.rewards.inRewardCredits')}`}
                </span>
              </div>
              <div className="ai00-x-credits-invite__stat">
                <span className="ai00-x-credits-invite__stat-label">
                  {t('invite.rewards.total')}
                </span>
                <span className="ai00-x-credits-invite__stat-value ds-data">
                  {summary ? (summary.rewards_total ?? 0) : '—'}
                </span>
              </div>
            </div>
            <p className="ai00-x-credits-invite__example">{t('invite.rewards.example')}</p>
          </>
        )}
      </section>

      {/* 邀请规则（折叠） */}
      <section className="ai00-x-credits-invite__rules" aria-label={t('invite.aria.rules')}>
        <button
          type="button"
          className="ai00-x-credits-invite__rules-toggle"
          onClick={() => setRulesOpen(open => !open)}
        >
          {t('invite.rules.title')} {rulesOpen ? '▲' : '▼'}
        </button>
        {rulesOpen && (
          <ul className="ai00-x-credits-invite__rules-list">
            <li>{t('invite.rules.item1')}</li>
            <li>{t('invite.rules.item2')}</li>
            <li>{t('invite.rules.item3')}</li>
            <li>{t('invite.rules.item4')}</li>
            <li>{t('invite.rules.item5')}</li>
          </ul>
        )}
      </section>

      {/* 邀请记录 */}
      <section className="ai00-x-credits-invite__records" aria-label={t('invite.aria.records')}>
        <header className="ai00-x-credits-invite__section-head">
          <Users size={16} aria-hidden />
          <h4>{t('invite.records.title')}</h4>
        </header>
        {loading ? (
          <Skeleton style={{ height: 'var(--size-gap-9)' }} />
        ) : invitees.length === 0 ? (
          <p className="ai00-x-credits-invite__empty">{t('invite.records.empty')}</p>
        ) : (
          <ul className="ai00-x-credits-invite__record-list">
            {invitees.map(item => {
              const meta = INVITEE_STATUS_META[item.status];
              return (
                <li key={item.id} className="ai00-x-credits-invite__record">
                  <span className="ai00-x-credits-invite__record-name">{item.nickname_masked}</span>
                  <span className="ai00-x-credits-invite__record-date ds-data">
                    {t('invite.records.registered', {
                      date: fmtDate(item.registered_at),
                    })}
                  </span>
                  <Tag color={meta.color}>{t(meta.key)}</Tag>
                  <span className="ai00-x-credits-invite__record-reward ds-data">
                    {item.reward_paid > 0
                      ? t('invite.records.paid', { credits: item.reward_paid })
                      : item.reward_accrued > 0
                        ? t('invite.records.accrued', { credits: item.reward_accrued })
                        : ''}
                  </span>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
};

export default InviteView;
