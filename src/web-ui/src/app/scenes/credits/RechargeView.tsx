/**
 * RechargeView — 积分包页（锚定页）。
 *
 * 积分包 = 永久积分：立即到账、永久有效；会员 = 会员积分（31 天内有效）+ 每日签到有奖。
 * 档位数据全部来自 GET /recharge/specs。
 * 纪律：积分只以积分数字展示，严禁出现任何"积分↔人民币换算率"。
 */

import React, { useEffect } from 'react';
import { Gift, Sparkles } from 'lucide-react';
import { confirmDialog, Skeleton } from '@/component-library';
import { useI18n } from '@/infrastructure/i18n';
import { useCreditsStore } from './creditsStore';
import type { RechargeSpec } from '@/infrastructure/api/service-api/BillingApi';

/** 分 → 元展示（整除不带小数，否则保留两位） */
function fmtYuan(priceCents: number): string {
  const yuan = priceCents / 100;
  return Number.isInteger(yuan) ? String(yuan) : yuan.toFixed(2);
}

const RechargeView: React.FC = () => {
  const { t } = useI18n('scenes/credits');
  const { specs, loadingSpecs, loadSpecs } = useCreditsStore();

  useEffect(() => {
    loadSpecs();
  }, [loadSpecs]);

  const handlePickSpec = async (spec: RechargeSpec) => {
    const totalCredits = spec.credits + (spec.bonus_credits || 0);
    const bonusNote =
      spec.bonus_credits > 0
        ? t('recharge.confirm.bonus', { credits: spec.bonus_credits.toLocaleString('en-US') })
        : '';
    await confirmDialog({
      title: t('recharge.confirm.title'),
      message: t('recharge.confirm.message', {
        credits: totalCredits.toLocaleString('en-US'),
        bonus: bonusNote,
        price: fmtYuan(spec.price_cents),
      }),
      type: 'info',
      confirmText: t('recharge.confirm.ok'),
      showCancel: false,
    });
  };

  return (
    <div className="ai00-x-credits-recharge">
      <p className="ai00-x-credits-recharge__lead">
        {t('recharge.leadPrefix')}
        <strong>{t('recharge.leadStrong')}</strong>
        {t('recharge.leadSuffix')}
      </p>

      {/* 档位九宫格 */}
      <section className="ai00-x-credits-recharge__grid" aria-label={t('recharge.gridAria')}>
        {loadingSpecs && specs.length === 0
          ? Array.from({ length: 3 }, (_, i) => (
              <Skeleton key={i} style={{ height: 'var(--size-gap-12)' }} />
            ))
          : specs.map(spec => {
              const hasBonus = spec.bonus_credits > 0;
              return (
                <button
                  key={spec.id}
                  type="button"
                  className="ai00-x-credits-recharge__card ds-hover-glow"
                  onClick={() => handlePickSpec(spec)}
                >
                  <span className="ai00-x-credits-recharge__instant">{t('recharge.instant')}</span>
                  {hasBonus && (
                    <span className="ai00-x-credits-recharge__bonus">
                      <Gift size={12} aria-hidden />
                      {t('recharge.bonus', { credits: spec.bonus_credits })}
                    </span>
                  )}
                  <span className="ai00-x-credits-recharge__credits ds-data">
                    {(spec.credits + (spec.bonus_credits || 0)).toLocaleString('en-US')}
                  </span>
                  <span className="ai00-x-credits-recharge__credits-unit">
                    <Sparkles size={12} aria-hidden />
                    {t('recharge.creditsUnit')}
                  </span>
                  <span className="ai00-x-credits-recharge__price ds-data">
                    ¥{fmtYuan(spec.price_cents)}
                  </span>
                </button>
              );
            })}
      </section>

      {!loadingSpecs && specs.length === 0 && (
        <p className="ai00-x-credits-recharge__empty">{t('recharge.empty')}</p>
      )}
    </div>
  );
};

export default RechargeView;
