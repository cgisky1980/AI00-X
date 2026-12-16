import React, { useEffect, useId, useMemo, useRef } from 'react';
import './DefaultBackground.css';

interface Props {
  style: React.CSSProperties;
}

/**
 * 内置默认动态背景 ——「远山暮色」。
 *
 * 定位：给 underlay 前景动画（草地 / 花圃 / 长椅 / 云与飞鸟 / 日月）当远景。
 * 用五层纸刻山脊 + 雾带 + 远湖 + 暖调地平线，营造由近及远的空气透视与立体感；
 * 纯 CSS/SVG，无网络、无文件依赖，首帧即可成像，不会白屏；不可编辑、不进壁纸工作台。
 *
 * 开销纪律：
 *   1) 动画只动 transform / opacity，无 canvas / rAF、无 blur 滤镜；
 *   2) 动画层保持个位数，周期 20s–118s；
 *   3) 尊重 prefers-reduced-motion（放慢但不停），页面不可见时暂停。
 */

const PALETTE = {
  sky0: '#04080e',
  sky1: '#071520',
  sky2: '#0c2732',
  sky3: '#163f4a',
  sky4: '#23535a',
  warmGlow: 'rgba(236, 148, 100, 0.36)',
  warmCore: 'rgba(255, 198, 142, 0.2)',
  coolGlow: 'rgba(110, 185, 205, 0.12)',
  farTop: '#4f7d89',
  farMid: '#315a66',
  farBase: '#1f3d48',
  midFarTop: '#2c5562',
  midFarMid: '#1b3944',
  midFarBase: '#122a34',
  midTop: '#1a3a46',
  midMid: '#10262f',
  midBase: '#0a1a22',
  nearTop: '#0e222b',
  nearBase: '#061119',
  pine: '#07141c',
  rim: '#c7eaec',
  snow: '#d6ecec',
} as const;

const FAR_RIDGE =
  'M0,448 L96,406 L168,428 L282,316 L356,384 L414,350 L472,300 L540,362 L624,332 L706,390 L792,322 L850,214 L920,300 L982,268 L1052,336 L1124,362 L1212,300 L1284,342 L1362,396 L1452,276 L1524,352 L1600,382 L1600,700 L0,700 Z';

const FAR_CAPS =
  'M282,316 L294,335 L287,332 L281,343 L275,332 L268,336 Z M850,214 L868,242 L858,237 L850,251 L841,236 L832,241 Z M1212,300 L1226,322 L1218,318 L1212,331 L1205,318 L1198,322 Z M1452,276 L1467,300 L1458,296 L1452,311 L1444,296 L1436,300 Z';

const MID_FAR_RIDGE =
  'M0,506 L74,476 L152,420 L222,456 L300,378 L372,432 L444,402 L522,458 L612,386 L692,432 L772,464 L850,414 L932,450 L1012,402 L1092,454 L1172,420 L1252,464 L1332,410 L1412,442 L1492,392 L1562,432 L1600,446 L1600,700 L0,700 Z';

const MID_FAR_CAPS =
  'M300,378 L311,396 L304,393 L299,403 L293,393 L287,396 Z M1492,392 L1503,409 L1497,406 L1492,415 L1486,406 L1480,409 Z';

const MID_RIDGE =
  'M0,562 L70,540 L142,492 L204,524 L282,470 L352,512 L422,480 L502,534 L582,498 L652,538 L732,512 L802,550 L882,494 L952,532 L1032,514 L1102,554 L1182,524 L1262,560 L1342,518 L1412,554 L1492,522 L1562,550 L1600,562 L1600,700 L0,700 Z';

const NEAR_RIDGE =
  'M0,520 C90,510 160,496 240,506 C320,516 390,492 470,498 C550,504 620,522 700,518 C780,514 850,492 930,494 C1010,496 1080,518 1160,522 C1240,526 1320,506 1400,498 C1480,490 1540,506 1600,512 L1600,700 L0,700 Z';

/** 确定性针叶林天际线（避免 Math.random，保证每次渲染一致；疏密高低成簇）。 */
function buildPineLine(): string {
  const parts: string[] = [];
  let x = -8;
  let i = 0;
  while (x < 1612) {
    const baseY = 512 + Math.sin(x * 0.007) * 12 + Math.sin(x * 0.019 + 1.3) * 5 + 4;
    const cluster = (Math.sin(i * 2.3) + 1) * 0.5;
    const height = 16 + cluster * 26 + Math.sin(i * 1.1) * 4;
    const width = 5 + cluster * 5;
    parts.push(
      `M${(x - width).toFixed(1)},${baseY.toFixed(1)} L${x.toFixed(1)},${(baseY - height).toFixed(1)} L${(x + width).toFixed(1)},${baseY.toFixed(1)} Z`,
    );
    x += 14 + ((i * 37) % 23);
    i++;
  }
  return parts.join(' ');
}

export function DefaultBackground({ style }: Props) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '');
  const rootRef = useRef<HTMLDivElement>(null);
  const pineLine = useMemo(buildPineLine, []);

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
        '--bg-sky-0': PALETTE.sky0,
        '--bg-sky-1': PALETTE.sky1,
        '--bg-sky-2': PALETTE.sky2,
        '--bg-sky-3': PALETTE.sky3,
        '--bg-sky-4': PALETTE.sky4,
        '--bg-warm-soft': PALETTE.warmGlow,
        '--bg-warm-core': PALETTE.warmCore,
        '--bg-cool-soft': PALETTE.coolGlow,
        '--bg-mist-rgb': '178, 216, 222',
        '--bg-mist-strong': 'rgba(214, 236, 236, 0.16)',
        '--bg-lake-rgb': '150, 200, 208',
      }) as React.CSSProperties,
    [],
  );

  const farFill = `${uid}-far-fill`;
  const midFarFill = `${uid}-midfar-fill`;
  const midFill = `${uid}-mid-fill`;
  const nearFill = `${uid}-near-fill`;
  const farRim = `${uid}-far-rim`;
  const midFarRim = `${uid}-midfar-rim`;
  const midRim = `${uid}-mid-rim`;
  const nearRim = `${uid}-near-rim`;

  return (
    <div ref={rootRef} className="ai00-default-bg" style={{ ...style, ...paletteStyle }} aria-hidden="true">
      <div className="ai00-default-bg__horizon-glow" />
      <div className="ai00-default-bg__stars" />
      <div className="ai00-default-bg__stars ai00-default-bg__stars--b" />

      <svg
        className="ai00-default-bg__range ai00-default-bg__range--far"
        viewBox="0 0 1600 700"
        preserveAspectRatio="none"
      >
        <defs>
          <linearGradient id={farFill} x1="0" y1="0" x2="0.25" y2="1">
            <stop offset="0%" stopColor={PALETTE.farTop} stopOpacity="0.95" />
            <stop offset="48%" stopColor={PALETTE.farMid} />
            <stop offset="100%" stopColor={PALETTE.farBase} />
          </linearGradient>
          <linearGradient id={farRim} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={PALETTE.rim} stopOpacity="0.42" />
            <stop offset="72%" stopColor={PALETTE.rim} stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={FAR_RIDGE} fill={`url(#${farFill})`} />
        <path d={FAR_CAPS} fill={PALETTE.snow} opacity="0.3" />
        <path d={FAR_RIDGE} fill="none" stroke={`url(#${farRim})`} strokeWidth="2" />
      </svg>

      <div className="ai00-default-bg__mist ai00-default-bg__mist--far" />

      <svg
        className="ai00-default-bg__range ai00-default-bg__range--midfar"
        viewBox="0 0 1600 700"
        preserveAspectRatio="none"
      >
        <defs>
          <linearGradient id={midFarFill} x1="0" y1="0" x2="0.2" y2="1">
            <stop offset="0%" stopColor={PALETTE.midFarTop} />
            <stop offset="55%" stopColor={PALETTE.midFarMid} />
            <stop offset="100%" stopColor={PALETTE.midFarBase} />
          </linearGradient>
          <linearGradient id={midFarRim} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={PALETTE.rim} stopOpacity="0.34" />
            <stop offset="72%" stopColor={PALETTE.rim} stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={MID_FAR_RIDGE} fill={`url(#${midFarFill})`} />
        <path d={MID_FAR_CAPS} fill={PALETTE.snow} opacity="0.22" />
        <path d={MID_FAR_RIDGE} fill="none" stroke={`url(#${midFarRim})`} strokeWidth="1.6" opacity="0.7" />
      </svg>

      <div className="ai00-default-bg__mist ai00-default-bg__mist--mid" />

      <svg
        className="ai00-default-bg__range ai00-default-bg__range--mid"
        viewBox="0 0 1600 700"
        preserveAspectRatio="none"
      >
        <defs>
          <linearGradient id={midFill} x1="0" y1="0" x2="0.15" y2="1">
            <stop offset="0%" stopColor={PALETTE.midTop} />
            <stop offset="56%" stopColor={PALETTE.midMid} />
            <stop offset="100%" stopColor={PALETTE.midBase} />
          </linearGradient>
          <linearGradient id={midRim} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={PALETTE.rim} stopOpacity="0.26" />
            <stop offset="72%" stopColor={PALETTE.rim} stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={MID_RIDGE} fill={`url(#${midFill})`} />
        <path d={MID_RIDGE} fill="none" stroke={`url(#${midRim})`} strokeWidth="1.4" opacity="0.38" />
      </svg>

      <div className="ai00-default-bg__lake" />

      <svg
        className="ai00-default-bg__range ai00-default-bg__range--near"
        viewBox="0 0 1600 700"
        preserveAspectRatio="none"
      >
        <defs>
          <linearGradient id={nearFill} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={PALETTE.nearTop} />
            <stop offset="100%" stopColor={PALETTE.nearBase} />
          </linearGradient>
          <linearGradient id={nearRim} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={PALETTE.rim} stopOpacity="0.2" />
            <stop offset="72%" stopColor={PALETTE.rim} stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={NEAR_RIDGE} fill={`url(#${nearFill})`} />
        <path d={pineLine} fill={PALETTE.pine} />
        <path d={NEAR_RIDGE} fill="none" stroke={`url(#${nearRim})`} strokeWidth="1.2" opacity="0.22" />
      </svg>
    </div>
  );
}
