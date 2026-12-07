/**
 * MembershipView — 会员页（充值包锚定）。
 *
 * 会员 = 会员积分（31 天内有效，额度同同价积分包）+ 账期内每日签到有奖（奖励积分）。
 * 即时到账 = 月积分 × 60%（与服务端 PLAN_INSTANT_RATIO 一致）。
 * 纪律：积分只以积分数字展示，严禁折算人民币汇率。
 */

import React, { useCallback, useEffect, useState } from 'react';
import { Button, toastWarning, Skeleton } from '@/component-library';
import { useI18n } from '@/infrastructure/i18n';
import { systemAPI } from '@/infrastructure/api';
import { fetchWithAuth } from '@/infrastructure/auth/fetchWithAuth';
import { useCreditsStore } from './creditsStore';
import type { PlanDefinition } from '@/infrastructure/api/service-api/BillingApi';

/** 与 server `backend.rs::PLAN_INSTANT_RATIO` 保持一致。 */
const PLAN_INSTANT_RATIO = 0.6;

/** 免费层每日签到区间（服务端 site_settings 默认值）。 */
const FREE_SIGNIN_MIN = 50;
const FREE_SIGNIN_MAX = 100;

type Translate = (key: string, options?: Record<string, unknown>) => string;

/** 已知档位走 i18n；服务端新增的未知档位回退 display_name。 */
function tierDisplayName(plan: PlanDefinition, t: Translate): string {
  return t(`plan.${plan.plan_tier}`, {
    defaultValue: plan.display_name || plan.plan_tier,
  });
}

/** 月价：分 → 元（整除不带小数，否则两位小数） */
function fmtPriceYuan(priceCents: number): string {
  const yuan = priceCents / 100;
  return Number.isInteger(yuan) ? String(yuan) : yuan.toFixed(2);
}

function fmtNum(value: number): string {
  return value.toLocaleString('en-US');
}

/** 倍率展示：整数不带小数，否则保留一位。 */
function fmtMultiplier(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

const MembershipView: React.FC = () => {
  const { t, currentLanguage } = useI18n('scenes/credits');
  const { summary, plans, loadingPlans, loadPlans } = useCreditsStore();
  const [plansError, setPlansError] = useState(false);
  const [checkoutBusy, setCheckoutBusy] = useState(false);
  const [testOrder, setTestOrder] = useState<string>();
  const [payment, setPayment] = useState<{
    paymentVerified: boolean;
    sandboxCredits?: number | null;
    sandboxExpiresAt?: string | null;
  }>();
  const sandbox = import.meta.env.DEV && import.meta.env.VITE_WAFFO_TEST_CHECKOUT === '1';
  const zh = currentLanguage === 'zh-CN';

  const openTestCheckout = async () => {
    setCheckoutBusy(true);
    try {
      const result = await fetchWithAuth<{ code: number; data?: { checkoutUrl: string; orderNo: string } }>(
        '/api/v1/me/checkout/waffo/test',
        { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ currency: 'CNY' }) },
      );
      if (result.code !== 0 || !result.data) throw new Error('Checkout unavailable');
      const link = new URL(result.data.checkoutUrl);
      if (link.origin !== 'https://pancake.waffo.ai') throw new Error('Invalid checkout origin');
      setTestOrder(result.data.orderNo);
      setPayment(undefined);
      await systemAPI.openExternal(link.href);
    } catch {
      toastWarning(zh ? '无法打开测试收银台，请稍后重试。' : 'Could not open test checkout. Try again later.');
    } finally {
      setCheckoutBusy(false);
    }
  };

  const refreshTestPayment = async () => {
    if (!testOrder) return;
    setCheckoutBusy(true);
    try {
      const result = await fetchWithAuth<{ code: number; data?: NonNullable<typeof payment> }>(
        `/api/v1/me/checkout/waffo/test/${encodeURIComponent(testOrder)}`,
      );
      if (result.code !== 0 || !result.data) throw new Error('Status unavailable');
      setPayment(result.data);
    } catch {
      toastWarning(zh ? '暂时无法查询测试订单。' : 'Could not check the test order.');
    } finally {
      setCheckoutBusy(false);
    }
  };

  const refreshPlans = useCallback(() => {
    setPlansError(false);
    loadPlans().catch(() => setPlansError(true));
  }, [loadPlans]);

  useEffect(() => {
    refreshPlans();
  }, [refreshPlans]);

  const handleUpgrade = (plan: PlanDefinition) => {
    toastWarning(t('membership.upgradeSoon', { name: tierDisplayName(plan, t) }));
  };

  const currentTier = summary?.plan_tier ?? null;

  return (
    <div className="ai00-x-credits-membership">
      <p className="ai00-x-credits-membership__lead">
        {t('membership.leadPrefix')}
        <strong>{t('membership.leadStrong')}</strong>
        {t('membership.leadSuffix')}
      </p>
      <p className="ai00-x-credits-membership__access">
        {t('membership.accessPrefix')}
        <strong>{t('plan.free')}</strong>
        {t('membership.accessFreeSuffix')}
        <strong>{t('plan.membership')}</strong>
        {t('membership.accessMemberSuffix')}
      </p>

      <section className="ai00-x-credits-plans" aria-label={t('membership.plansAria')}>
        {loadingPlans && plans.length === 0
          ? Array.from({ length: 4 }, (_, i) => (
              <Skeleton key={i} style={{ height: 'var(--size-gap-14)' }} />
            ))
          : plans.map(plan => {
              const isFree = plan.price_cents <= 0;
              const isCurrent = plan.plan_tier === currentTier;
              const period = plan.period_days && plan.period_days > 0 ? plan.period_days : 31;
              const instant = Math.round(plan.monthly_credits * PLAN_INSTANT_RATIO);
              const positionKey = `membership.position.${plan.plan_tier}`;
              const positionLevel = t(`${positionKey}.level`, {
                defaultValue: t('membership.position.fallback.level'),
              });
              const positionDetail = t(`${positionKey}.detail`, {
                defaultValue: t('membership.position.fallback.detail'),
              });
              // 签到倍率以免费版为基准：下限/免费下限 与 上限/免费上限 一致时显示单值，否则显示区间。
              const signinMin = plan.signin_daily_min ?? 0;
              const signinMax = plan.signin_daily_max ?? 0;
              const freeRatioMin = signinMin > 0 ? signinMin / FREE_SIGNIN_MIN : 0;
              const freeRatioMax = signinMax > 0 ? signinMax / FREE_SIGNIN_MAX : 0;
              const multiplierText =
                freeRatioMin > 0 && freeRatioMax > 0
                  ? Math.abs(freeRatioMin - freeRatioMax) < 0.05
                    ? fmtMultiplier(freeRatioMin)
                    : `${fmtMultiplier(Math.min(freeRatioMin, freeRatioMax))}–${fmtMultiplier(
                        Math.max(freeRatioMin, freeRatioMax)
                      )}`
                  : '';

              return (
                <article
                  key={plan.id}
                  className={[
                    'ai00-x-credits-plan-card',
                    isCurrent && 'ai00-x-credits-plan-card--current',
                  ].filter(Boolean).join(' ')}
                  aria-current={isCurrent ? 'true' : undefined}
                >
                  {isCurrent && (
                    <span className="ai00-x-credits-plan-card__ribbon">
                      {t('membership.currentBadge')}
                    </span>
                  )}
                  <h4 className="ai00-x-credits-plan-card__name">
                    {tierDisplayName(plan, t)}
                  </h4>
                  <p className="ai00-x-credits-plan-card__audience">
                    <span className="ai00-x-credits-plan-card__audience-level">
                      {positionLevel}
                    </span>
                    <span className="ai00-x-credits-plan-card__audience-detail">
                      {positionDetail}
                    </span>
                  </p>
                  <div className="ai00-x-credits-plan-card__price ds-data">
                    {isFree ? t('membership.free') : `¥${fmtPriceYuan(plan.price_cents)}`}
                    {!isFree && (
                      <span className="ai00-x-credits-plan-card__price-unit">
                        {t('membership.priceUnit', { days: period })}
                      </span>
                    )}
                  </div>

                  {isFree ? (
                    <>
                      <div className="ai00-x-credits-plan-card__instant">
                        <span className="ai00-x-credits-plan-card__instant-value ds-data">
                          {FREE_SIGNIN_MIN}–{FREE_SIGNIN_MAX}
                        </span>
                        <span className="ai00-x-credits-plan-card__instant-note">
                          {t('membership.freeSigninNote')}
                        </span>
                      </div>
                      <div className="ai00-x-credits-plan-card__free-notes">
                        <p className="ai00-x-credits-plan-card__free-note">
                          {t('membership.freeNote')}
                        </p>
                        <p className="ai00-x-credits-plan-card__free-hint">
                          {t('membership.freeHint')}
                        </p>
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="ai00-x-credits-plan-card__instant">
                        <span className="ai00-x-credits-plan-card__instant-value ds-data">
                          {fmtNum(instant)}
                        </span>
                        <span className="ai00-x-credits-plan-card__instant-note">
                          {t('membership.instantNote', { days: period })}
                        </span>
                      </div>
                      <p className="ai00-x-credits-plan-card__perks">
                        <span>{t('membership.perks.allModels')}</span>
                        <span>
                          {multiplierText
                            ? t('membership.perks.signin', { multiplier: multiplierText })
                            : t('membership.perks.signinOnly')}
                        </span>
                      </p>
                    </>
                  )}

                  <div className="ai00-x-credits-plan-card__action">
                    {sandbox && plan.plan_tier === 'basic' ? (
                      <Button variant="secondary" size="small" disabled={checkoutBusy} onClick={() => void openTestCheckout()}>
                        {zh ? '测试付款' : 'Test payment'}
                      </Button>
                    ) : isCurrent ? (
                      <Button variant="secondary" size="small" disabled>
                        {t('membership.current')}
                      </Button>
                    ) : (
                      <Button
                        variant="primary"
                        size="small"
                        onClick={() => handleUpgrade(plan)}
                      >
                        {t('membership.upgrade')}
                      </Button>
                    )}
                  </div>
                </article>
              );
            })}
      </section>

      {plansError && plans.length === 0 && (
        <p className="ai00-x-credits-membership__footnote">
          {zh ? '套餐加载失败，请重试。' : 'Could not load plans. Please retry.'}{' '}
          <Button variant="secondary" size="small" onClick={refreshPlans}>
            {zh ? '重试' : 'Retry'}
          </Button>
        </p>
      )}

      <p className="ai00-x-credits-membership__footnote">{t('membership.footnote')}</p>
      {sandbox && testOrder && (
        <p role="status" className="ai00-x-credits-membership__footnote">
          {payment?.paymentVerified ? (
            <>
              {zh ? '测试付款已验证。' : 'Test payment verified.'}{' '}
              {payment.sandboxCredits != null && payment.sandboxExpiresAt && (
                zh
                  ? `已发放 ${fmtNum(payment.sandboxCredits)} 测试积分，有效期至 ${payment.sandboxExpiresAt.slice(0, 10)}（UTC）。`
                  : `${fmtNum(payment.sandboxCredits)} test credits issued, valid through ${payment.sandboxExpiresAt.slice(0, 10)} (UTC).`
              )}
            </>
          ) : (
            <>
              {zh ? '等待确认测试付款。' : 'Waiting for test payment confirmation.'}{' '}
              <Button variant="secondary" size="small" disabled={checkoutBusy} onClick={() => void refreshTestPayment()}>
                {zh ? '查询付款状态' : 'Check payment status'}
              </Button>
            </>
          )}
        </p>
      )}
    </div>
  );
};

export default MembershipView;
