import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import './DefaultBackground.css';

interface Props {
  style: React.CSSProperties;
}

/**
 * 内置默认动态背景 ——「墨汐」。
 *
 * 这是智能桌面的出厂背景：纯 CSS 合成层动画（transform / opacity），
 * 不依赖网络、文件或壁纸工程，因此启动首帧即可成像，不会出现白屏；
 * 也不可编辑、不出现在动态背景工作台的项目列表里。
 *
 * 开销纪律：
 *   1) 只动 transform / opacity，无 canvas / rAF；
 *   2) 动画元素 ≤ 8，无大面积 blur/backdrop-filter；
 *   3) 尊重 prefers-reduced-motion（降档但不停），不可见时暂停。
 */
export function DefaultBackground({ style }: Props) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '');
  const farGrad = `ai00-default-far-${uid}`;
  const nearGrad = `ai00-default-near-${uid}`;
  const rootRef = useRef<HTMLDivElement>(null);
  const [now, setNow] = useState(() => new Date());

  useEffect(() => {
    const timer = window.setInterval(() => setNow(new Date()), 20000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    const sync = () => el.classList.toggle('is-idle', document.hidden);
    document.addEventListener('visibilitychange', sync);
    sync();
    return () => document.removeEventListener('visibilitychange', sync);
  }, []);

  const paletteStyle = useMemo(
    () =>
      ({
        '--bg-ink0': '#05070a',
        '--bg-ink1': '#0a1117',
        '--bg-ink2': '#111c24',
        '--bg-qing-rgb': '92, 141, 162',
        '--bg-shu-rgb': '176, 66, 46',
        '--bg-paper-rgb': '242, 239, 232',
        '--bg-paper-strong': 'rgba(242, 239, 232, 0.88)',
        '--bg-paper-soft': 'rgba(242, 239, 232, 0.56)',
        '--bg-paper-mute': 'rgba(242, 239, 232, 0.34)',
        '--bg-qing-line': 'rgba(92, 141, 162, 0.42)',
        '--bg-qing-arc': 'rgba(92, 141, 162, 0.55)',
        '--bg-shu-soft': 'rgba(176, 66, 46, 0.88)',
      }) as React.CSSProperties,
    [],
  );

  const time = `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`;
  const date = `${now.getFullYear()}.${String(now.getMonth() + 1).padStart(2, '0')}.${String(now.getDate()).padStart(2, '0')}`;
  const weekday = now.toLocaleDateString(undefined, { weekday: 'short' });

  return (
    <div ref={rootRef} className="ai00-default-bg" style={{ ...style, ...paletteStyle }} aria-hidden="true">
      <div className="ai00-default-bg__glow ai00-default-bg__glow--qing" />
      <div className="ai00-default-bg__glow ai00-default-bg__glow--deep" />
      <div className="ai00-default-bg__glow ai00-default-bg__glow--ember" />

      <div className="ai00-default-bg__halo">
        <span className="ai00-default-bg__halo-glow" />
        <span className="ai00-default-bg__halo-ring" />
        <svg className="ai00-default-bg__halo-arc" viewBox="0 0 200 200" fill="none">
          <circle
            cx="100"
            cy="100"
            r="86"
            stroke="currentColor"
            strokeWidth="0.8"
            strokeDasharray="10 22"
            strokeLinecap="round"
          />
        </svg>
      </div>

      <div className="ai00-default-bg__ridge ai00-default-bg__ridge--far">
        <svg viewBox="0 0 1440 520" preserveAspectRatio="none">
          <defs>
            <linearGradient id={farGrad} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#16242e" stopOpacity="0.82" />
              <stop offset="100%" stopColor="#070b0f" stopOpacity="0.96" />
            </linearGradient>
          </defs>
          <path
            d="M0,310 C120,286 196,236 300,252 C392,266 452,196 556,174 C650,154 704,226 800,236 C892,246 960,188 1060,170 C1162,152 1240,236 1330,248 C1384,255 1416,270 1440,274 L1440,520 L0,520 Z"
            fill={`url(#${farGrad})`}
          />
        </svg>
      </div>

      <div className="ai00-default-bg__ridge ai00-default-bg__ridge--near">
        <svg viewBox="0 0 1440 520" preserveAspectRatio="none">
          <defs>
            <linearGradient id={nearGrad} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#0c151b" stopOpacity="0.94" />
              <stop offset="100%" stopColor="#05070a" stopOpacity="1" />
            </linearGradient>
          </defs>
          <path
            d="M0,388 C110,360 218,330 332,350 C430,368 500,318 604,300 C700,284 770,336 872,346 C972,356 1046,318 1146,322 C1250,326 1344,366 1440,378 L1440,520 L0,520 Z"
            fill={`url(#${nearGrad})`}
          />
          <path
            d="M0,388 C110,360 218,330 332,350 C430,368 500,318 604,300 C700,284 770,336 872,346 C972,356 1046,318 1146,322 C1250,326 1344,366 1440,378"
            fill="none"
            stroke="#5c8da2"
            strokeOpacity="0.22"
            strokeWidth="1"
          />
        </svg>
      </div>

      <div className="ai00-default-bg__dust" />

      <div className="ai00-default-bg__topbar">
        <div className="ai00-default-bg__brand">
          <div className="ai00-default-bg__seal">
            <svg viewBox="0 0 24 24" fill="none">
              <defs>
                <mask id={`${uid}-seal-mask`}>
                  <rect width="24" height="24" fill="white" />
                  <circle cx="12" cy="12" r="8.5" fill="black" />
                </mask>
              </defs>
              <g
                stroke="currentColor"
                strokeWidth="4"
                strokeLinecap="round"
                mask={`url(#${uid}-seal-mask)`}
              >
                <line x1="3" y1="3" x2="21" y2="21" />
                <line x1="21" y1="3" x2="3" y2="21" />
              </g>
              <circle cx="12" cy="12" r="8.5" stroke="currentColor" strokeWidth="1.6" />
              <circle cx="8.5" cy="12" r="1.5" fill="currentColor" />
              <circle cx="15.5" cy="12" r="1.5" fill="currentColor" />
            </svg>
          </div>
          <div className="ai00-default-bg__brand-text">
            <div className="ai00-default-bg__name">Ai00-X</div>
            <div className="ai00-default-bg__tag">Ink lives · 墨为骨 青为神</div>
          </div>
        </div>
        <div className="ai00-default-bg__clock">
          <div className="ai00-default-bg__time">{time}</div>
          <div className="ai00-default-bg__date">
            {date} &nbsp;{weekday}
          </div>
        </div>
      </div>
    </div>
  );
}
