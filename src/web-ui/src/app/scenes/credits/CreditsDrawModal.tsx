/**
 * CreditsDrawModal — 每日签到有奖 / 每日签到客户端表现层。
 *
 * 会员（plan_return）：弹出签到层，显示今日奖励区间；点击按钮后数字滚轮
 * 逐位滚动、从右到左依次锁定，最终停在服务端实际发放的点数上。
 * 免费（free_reward）：同一层，奖励仅可用于指定模型。
 * 动效遵守 `data-motion="reduced"`：该档下跳过滚动，直接落在结果。
 */

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Button, Modal } from '@/component-library';
import { Sparkles } from 'lucide-react';
import { useI18n } from '@/infrastructure/i18n';
import { useCreditsStore } from './creditsStore';
import type { SigninSource } from '@/infrastructure/api/service-api/BillingApi';
import './CreditsDrawModal.scss';

export interface CreditsDrawModalProps {
  isOpen: boolean;
  onClose: () => void;
  source: SigninSource;
  /** 今日可领区间 */
  min: number;
  max: number;
  /** 打开时是否已经领过（父组件状态；抽完后由 store 刷新） */
  todaySigned: boolean;
}

type Phase = 'idle' | 'spinning' | 'done' | 'error';

const DIGITS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

/** 滚动节拍 / 逐位锁定间隔 / 最短滚动时长（ms） */
const SPIN_TICK_MS = 65;
const LOCK_STEP_MS = 140;
const MIN_SPIN_MS = 1000;

const fmtNum = (value: number): string => value.toLocaleString('en-US');

const sleep = (ms: number): Promise<void> =>
  new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });

const prefersReducedMotion = (): boolean =>
  typeof document !== 'undefined' &&
  document.documentElement.getAttribute('data-motion') === 'reduced';

/** 单列数字滚轮：0–9 竖排，按当前数字 translateY。 */
const DigitReel: React.FC<{ digit: number; dim: boolean }> = ({ digit, dim }) => (
  <span className={`ai00-x-draw__digit${dim ? ' is-zero' : ''}`}>
    <span
      className="ai00-x-draw__strip"
      style={{ transform: `translateY(-${digit}em)` }}
      aria-hidden
    >
      {DIGITS.map((value) => (
        <span key={value} className="ai00-x-draw__cell">
          {value}
        </span>
      ))}
    </span>
  </span>
);

export const CreditsDrawModal: React.FC<CreditsDrawModalProps> = ({
  isOpen,
  onClose,
  source,
  min,
  max,
  todaySigned,
}) => {
  const { t } = useI18n('scenes/credits');
  const doSignin = useCreditsStore((s) => s.doSignin);

  const [phase, setPhase] = useState<Phase>('idle');
  const [reelDigits, setReelDigits] = useState<number[]>([]);
  const [result, setResult] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState('');

  const spinTimer = useRef<number | null>(null);
  const spinning = useRef(false);
  const locked = useRef<boolean[]>([]);
  const tickCount = useRef(0);
  const drawStartedAt = useRef(0);

  const isPlanDraw = source === 'plan_return';
  const digitCount = Math.max(String(Math.max(max, 0)).length, 1);
  const digits = Array.from({ length: digitCount }, (_, i) => reelDigits[i] ?? 0);
  const firstNonZero = digits.findIndex((d) => d !== 0);
  const rangeText = `${fmtNum(min)}–${fmtNum(max)}`;

  const stopSpin = useCallback((): void => {
    spinning.current = false;
    if (spinTimer.current !== null) {
      window.clearTimeout(spinTimer.current);
      spinTimer.current = null;
    }
  }, []);

  useEffect(() => () => stopSpin(), [stopSpin]);

  // 每次打开重置
  useEffect(() => {
    if (!isOpen) return;
    stopSpin();
    locked.current = [];
    setPhase('idle');
    setReelDigits(Array.from({ length: digitCount }, () => 0));
    setResult(null);
    setErrorMsg('');
  }, [isOpen, digitCount, stopSpin]);

  const startSpin = useCallback((): void => {
    spinning.current = true;
    tickCount.current = 0;
    const tick = (): void => {
      if (!spinning.current) return;
      tickCount.current += 1;
      setReelDigits((prev) => {
        const next = Array.from(
          { length: digitCount },
          (_, i) => prev[i] ?? 0,
        );
        // 里程表式滚动：低位每拍进位，高位按位权降速
        for (let i = 0; i < digitCount; i++) {
          if (locked.current[i]) continue;
          if (tickCount.current % (digitCount - i) === 0) {
            next[i] = (next[i] + 1) % 10;
          }
        }
        return next;
      });
      spinTimer.current = window.setTimeout(tick, SPIN_TICK_MS);
    };
    tick();
  }, [digitCount]);

  const runDraw = useCallback(async (): Promise<void> => {
    if (phase === 'spinning' || phase === 'done') return;
    setPhase('spinning');
    setErrorMsg('');
    setResult(null);
    locked.current = Array.from({ length: digitCount }, () => false);
    drawStartedAt.current = Date.now();

    const reduced = prefersReducedMotion();
    if (!reduced) startSpin();

    try {
      const res = await doSignin();
      if (res.already_signed) {
        stopSpin();
        setPhase('done');
        setReelDigits(Array.from({ length: digitCount }, () => 0));
        setResult(null);
        return;
      }

      const finalDigits = String(Math.max(res.credits_granted, 0))
        .padStart(digitCount, '0')
        .split('')
        .map(Number);

      if (reduced) {
        setReelDigits(finalDigits);
      } else {
        const elapsed = Date.now() - drawStartedAt.current;
        if (elapsed < MIN_SPIN_MS) await sleep(MIN_SPIN_MS - elapsed);
        // 从右到左逐位锁定：个位先停，高位继续滚动，最高位落定即结果
        for (let i = digitCount - 1; i >= 0; i--) {
          locked.current[i] = true;
          setReelDigits((prev) =>
            prev.map((digit, index) => (index === i ? finalDigits[i] : digit)),
          );
          if (i > 0) await sleep(LOCK_STEP_MS);
        }
      }

      stopSpin();
      setResult(res.credits_granted);
      setPhase('done');
    } catch {
      stopSpin();
      setPhase('error');
      setErrorMsg(t('draw.error'));
    }
  }, [phase, digitCount, doSignin, startSpin, stopSpin, t]);

  const showDone = phase === 'done' || (phase === 'idle' && todaySigned);
  const doneWithoutResult = showDone && result === null;

  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      title={t(isPlanDraw ? 'draw.title.plan' : 'draw.title.free')}
      size="small"
      contentBare
    >
      <div className={`ai00-x-draw${phase === 'spinning' ? ' is-spinning' : ''}`}>
        <div className="ai00-x-draw__range">
          <Sparkles size={14} aria-hidden />
          {t(isPlanDraw ? 'draw.range.plan' : 'draw.range.free', { range: rangeText })}
        </div>

        <div className="ai00-x-draw__reel" aria-live="polite">
          {digits.map((digit, index) => (
            <DigitReel
              key={index}
              digit={digit}
              dim={showDone && firstNonZero !== -1 && index < firstNonZero}
            />
          ))}
          <span className="ai00-x-draw__unit">{t('draw.unit')}</span>
        </div>

        {phase === 'spinning' && (
          <p className="ai00-x-draw__hint">{t('draw.spinning')}</p>
        )}

        {!showDone && phase !== 'spinning' && (
          <Button variant="primary" size="small" onClick={() => void runDraw()}>
            {t(isPlanDraw ? 'draw.button.plan' : 'draw.button.free')}
          </Button>
        )}

        {showDone && (
          <div className="ai00-x-draw__result">
            {doneWithoutResult ? (
              <p className="ai00-x-draw__result-text">{t('draw.result.already')}</p>
            ) : (
              <p className="ai00-x-draw__result-text">
                {t('draw.result.prefix')}
                <strong className="ai00-x-draw__result-value ds-data">{fmtNum(result ?? 0)}</strong>
                {t('draw.result.suffix')}
              </p>
            )}
            <Button variant="primary" size="small" onClick={onClose}>
              {t('draw.close')}
            </Button>
          </div>
        )}

        {phase === 'error' && (
          <div className="ai00-x-draw__result">
            <p className="ai00-x-draw__error">{errorMsg}</p>
            <Button variant="secondary" size="small" onClick={() => void runDraw()}>
              {t('draw.retry')}
            </Button>
          </div>
        )}

        <p className="ai00-x-draw__note">
          {t(isPlanDraw ? 'draw.note.plan' : 'draw.note.free')}
        </p>
      </div>
    </Modal>
  );
};

export default CreditsDrawModal;
