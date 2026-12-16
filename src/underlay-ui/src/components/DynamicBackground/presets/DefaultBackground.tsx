import React, { useEffect, useId, useMemo, useRef } from 'react';
import './DefaultBackground.css';

interface Props {
  style: React.CSSProperties;
}

/**
 * 内置默认动态背景 ——「晴岚山谷」。
 *
 * 定位：给 underlay 前景动画（草地 / 花圃 / 长椅 / 云与飞鸟 / 日月）当远景。
 * 风格：日式手绘卡通田园 —— 晴空积云、淡蓝远峰、青绿山丘、瀑布溪流、
 * 山间小城堡与红顶小屋、风车与圆润树丛；明亮通透且有前后景深。
 * 纯 SVG + CSS，无网络/文件依赖，首帧即可成像，不会白屏；不可编辑、不进壁纸工作台。
 *
 * 开销纪律：
 *   1) 动画只动 transform / opacity，无 canvas / rAF、无 blur 滤镜；
 *   2) 动画元素个位数，周期 16s–190s；
 *   3) 尊重 prefers-reduced-motion（放慢但不停），页面不可见时暂停。
 */

const PALETTE = {
  sky0: '#2f9fe0',
  sky1: '#56c1ef',
  sky2: '#8bd9f4',
  sky3: '#bdecf7',
  sky4: '#e3f6e8',
  sky5: '#eef7d8',
  sunGlow: 'rgba(255, 250, 224, 0.72)',
  sunSoft: 'rgba(255, 244, 200, 0.26)',
  horizonWarm: 'rgba(255, 243, 196, 0.5)',
} as const;

interface TreeTones {
  trunk: string;
  dark: string;
  mid: string;
  light: string;
  sun: string;
  shadow: string;
}

const DISTANT_TONES: TreeTones = {
  trunk: '#567069',
  dark: '#448f73',
  mid: '#63b37f',
  light: '#96d492',
  sun: '#c4eaa0',
  shadow: '#2f6e63',
};

const MID_TONES: TreeTones = {
  trunk: '#6a4f3b',
  dark: '#1f7050',
  mid: '#3d9a5a',
  light: '#8bd46b',
  sun: '#c8ee84',
  shadow: '#16513c',
};

const NEAR_TONES: TreeTones = {
  trunk: '#4f3a2d',
  dark: '#124f3d',
  mid: '#237a52',
  light: '#4eae64',
  sun: '#8fd67a',
  shadow: '#0c3d31',
};

const CLOUD_PUFFS: ReadonlyArray<readonly [number, number, number]> = [
  [96, 122, 30],
  [132, 108, 38],
  [178, 96, 42],
  [226, 104, 40],
  [274, 112, 36],
  [318, 126, 26],
  [214, 64, 36],
  [166, 76, 30],
  [252, 84, 28],
];

function RoundTree({
  x,
  y,
  s,
  tones,
}: {
  x: number;
  y: number;
  s: number;
  tones: TreeTones;
}) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`}>
      <ellipse cx="0" cy="2" rx="20" ry="5" fill={tones.shadow} opacity="0.28" />
      <rect x="-4" y="-6" width="8" height="18" rx="3" fill={tones.trunk} />
      <path
        d="M-26,-12 a18,18 0 0 1 15,-24 a20,20 0 0 1 37,-2 a17,17 0 0 1 4,29 a16,16 0 0 1 -18,7 h-24 a15,15 0 0 1 -14,-10 z"
        fill={tones.dark}
      />
      <circle cx="-12" cy="-30" r="15" fill={tones.mid} />
      <circle cx="9" cy="-34" r="16" fill={tones.mid} />
      <circle cx="19" cy="-22" r="12" fill={tones.dark} />
      <ellipse cx="-9" cy="-39" rx="12" ry="7" fill={tones.light} />
      <ellipse cx="7" cy="-41" rx="9" ry="5" fill={tones.sun} opacity="0.85" />
      <circle cx="20" cy="-27" r="3" fill={tones.sun} opacity="0.6" />
    </g>
  );
}

function PineTree({
  x,
  y,
  s,
  tones,
}: {
  x: number;
  y: number;
  s: number;
  tones: TreeTones;
}) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`}>
      <ellipse cx="0" cy="1" rx="12" ry="4" fill={tones.shadow} opacity="0.26" />
      <rect x="-3" y="-4" width="6" height="10" rx="2" fill={tones.trunk} />
      <path d="M0,-50 L10,-30 H5 L17,-12 H9 L22,4 H0 Z" fill={tones.dark} />
      <path d="M0,-50 L-10,-30 H-5 L-17,-12 H-9 L-22,4 H0 Z" fill={tones.mid} />
      <path d="M0,-50 L-7,-35 H-3 L-11,-22 H0 Z" fill={tones.light} opacity="0.75" />
    </g>
  );
}

function Cottage({ x, y, s, mirror = false }: { x: number; y: number; s: number; mirror?: boolean }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${mirror ? -s : s} ${s})`}>
      <ellipse cx="0" cy="1" rx="24" ry="5" fill="#1e5c45" opacity="0.25" />
      <rect x="-18" y="-17" width="36" height="22" fill="#fff3da" />
      <rect x="0" y="-17" width="18" height="22" fill="#e8cfaa" />
      <polygon points="-23,-17 0,-36 23,-17" fill="#ef825c" />
      <polygon points="0,-36 23,-17 0,-17" fill="#c9593f" />
      <rect x="-12" y="-34" width="5" height="13" fill="#c3a689" />
      <rect x="-13" y="-36" width="7" height="3" rx="1" fill="#a98668" />
      <rect x="-7" y="-10" width="8" height="9" rx="1" fill="#ffe1a0" />
      <rect x="7" y="-12" width="6" height="6" rx="1" fill="#5d8090" />
      <rect x="-15" y="-11" width="4" height="5" rx="1" fill="#5d8090" />
    </g>
  );
}

function Windmill({ x, y, s }: { x: number; y: number; s: number }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`}>
      <ellipse cx="0" cy="1" rx="18" ry="4" fill="#1e5c45" opacity="0.25" />
      <path d="M-12,0 L-7,-42 L7,-42 L12,0 Z" fill="#fbf2dc" />
      <path d="M0,0 L0,-42 L7,-42 L12,0 Z" fill="#dcc9a5" />
      <polygon points="-10,-42 0,-58 10,-42" fill="#c96a4e" />
      <polygon points="0,-58 10,-42 0,-42" fill="#a64f3c" />
      <rect x="-4" y="-16" width="5" height="7" rx="1" fill="#5d8090" />
      <g className="ai00-default-bg__windmill-blades">
        <g fill="#fff8e6" stroke="#d3bf98" strokeWidth="0.8">
          <path d="M0,-46 L4,-46 L7,-76 L-2,-74 Z" />
          <path d="M0,-46 L0,-50 L30,-53 L28,-62 Z" transform="rotate(90 0 -46)" />
          <path d="M0,-46 L4,-46 L7,-76 L-2,-74 Z" transform="rotate(180 0 -46)" />
          <path d="M0,-46 L0,-50 L30,-53 L28,-62 Z" transform="rotate(270 0 -46)" />
        </g>
        <circle cx="0" cy="-46" r="4" fill="#b7895f" />
      </g>
    </g>
  );
}

function CloudShape() {
  return (
    <svg viewBox="0 0 420 190" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
      <g fill="#cfe6f3" opacity="0.92">
        {CLOUD_PUFFS.map(([cx, cy, r], i) => (
          <circle key={`s${i}`} cx={cx + 8} cy={cy + 10} r={r} />
        ))}
        <ellipse cx="216" cy="152" rx="154" ry="24" />
      </g>
      <g fill="#ffffff">
        {CLOUD_PUFFS.map(([cx, cy, r], i) => (
          <circle key={`m${i}`} cx={cx} cy={cy} r={r} />
        ))}
        <ellipse cx="208" cy="142" rx="148" ry="22" />
      </g>
      <path d="M64,132 C110,164 310,170 366,136 C330,174 110,178 64,132 Z" fill="#b9d9ec" opacity="0.55" />
      <g fill="#fff6dc" opacity="0.82">
        <ellipse cx="196" cy="72" rx="26" ry="16" />
        <ellipse cx="150" cy="92" rx="20" ry="13" />
        <ellipse cx="248" cy="88" rx="18" ry="12" />
      </g>
    </svg>
  );
}

const FAR_RIDGE =
  'M0,450 L64,386 L118,408 L196,318 L258,356 L322,262 L380,302 L438,276 L504,206 L560,262 L614,230 L680,306 L742,272 L806,198 L862,254 L920,224 L988,308 L1052,280 L1112,338 L1172,306 L1238,236 L1294,286 L1360,254 L1428,326 L1488,300 L1540,348 L1600,326 L1600,800 L0,800 Z';

const FAR_CAPS =
  'M322,262 L332,279 L326,275 L321,286 L316,275 L310,279 Z M504,206 L519,229 L510,224 L503,239 L496,223 L488,228 Z M806,198 L821,222 L812,217 L805,233 L797,216 L789,222 Z M1238,236 L1252,258 L1244,253 L1237,266 L1230,253 L1222,257 Z M1428,326 L1437,342 L1431,338 L1427,348 L1422,338 L1417,342 Z';

const FAR_FACETS =
  'M504,206 L438,276 L466,288 L492,252 Z M806,198 L742,272 L766,286 L796,248 Z M1238,236 L1172,306 L1196,318 L1226,280 Z M322,262 L258,356 L284,362 L310,312 Z';

const DISTANT_HILL =
  'M330,472 C390,434 430,408 492,400 C556,392 608,426 676,454 C720,472 752,488 790,504 L820,560 L300,560 Z';

const MID_FAR_HILL =
  'M0,548 C80,514 152,482 236,492 C320,502 384,470 462,458 C540,446 606,480 684,500 C760,520 830,484 908,472 C986,460 1050,498 1128,514 C1204,530 1280,502 1358,486 C1436,470 1508,500 1600,516 L1600,800 L0,800 Z';

const WATERFALL_CLIFF =
  'M1004,548 L1034,474 L1084,442 L1132,458 L1166,508 L1162,640 L1008,640 Z';

const WATERFALL_CLIFF_CAP =
  'M1028,480 C1046,456 1076,438 1108,446 C1128,451 1146,462 1152,476 C1124,466 1100,466 1080,472 C1062,477 1046,482 1028,480 Z';

const LEFT_CLIFF = 'M150,604 L176,538 L214,516 L252,532 L276,586 L268,644 L156,644 Z';
const LEFT_CLIFF_CAP =
  'M172,542 C186,524 206,514 226,520 C242,525 256,536 260,548 C238,540 212,542 172,542 Z';

const RIVER =
  'M110,700 C260,682 410,672 560,674 C710,676 850,670 980,656 C1030,650 1066,642 1092,638 C1120,632 1170,632 1200,642 C1236,654 1236,680 1180,696 C1080,716 960,722 820,718 C680,714 540,716 400,724 C300,730 200,738 110,742 Z';

const MID_HILL =
  'M0,636 C80,606 160,582 250,590 C340,598 410,574 500,560 C590,546 650,584 730,614 C810,644 870,676 950,692 C1010,704 1080,712 1150,708 C1200,704 1240,672 1280,624 C1320,580 1390,572 1470,590 C1520,600 1560,602 1600,606 L1600,800 L0,800 Z';

const NEAR_HILL =
  'M0,734 C90,714 170,702 250,714 C330,726 410,708 500,710 C590,712 660,730 740,734 C820,738 900,728 990,724 C1080,720 1160,728 1240,732 C1320,736 1400,720 1480,714 C1530,710 1570,718 1600,722 L1600,800 L0,800 Z';

const MID_FAR_TREES: ReadonlyArray<{
  x: number;
  y: number;
  s: number;
  kind: 'round' | 'pine';
}> = [
  { x: 62, y: 532, s: 0.62, kind: 'round' },
  { x: 118, y: 514, s: 0.56, kind: 'round' },
  { x: 176, y: 500, s: 0.68, kind: 'round' },
  { x: 248, y: 506, s: 0.55, kind: 'pine' },
  { x: 404, y: 484, s: 0.7, kind: 'round' },
  { x: 470, y: 470, s: 0.6, kind: 'pine' },
  { x: 640, y: 494, s: 0.62, kind: 'round' },
  { x: 704, y: 508, s: 0.52, kind: 'pine' },
  { x: 858, y: 492, s: 0.62, kind: 'round' },
  { x: 920, y: 486, s: 0.55, kind: 'pine' },
  { x: 976, y: 484, s: 0.5, kind: 'round' },
  { x: 1230, y: 532, s: 0.58, kind: 'round' },
  { x: 1312, y: 510, s: 0.66, kind: 'round' },
  { x: 1390, y: 494, s: 0.55, kind: 'pine' },
  { x: 1470, y: 500, s: 0.68, kind: 'round' },
  { x: 1540, y: 514, s: 0.56, kind: 'round' },
  { x: 1584, y: 520, s: 0.6, kind: 'pine' },
];

const MID_TREES: ReadonlyArray<{
  x: number;
  y: number;
  s: number;
  kind: 'round' | 'pine';
}> = [
  { x: 38, y: 630, s: 1.3, kind: 'round' },
  { x: 104, y: 608, s: 1.0, kind: 'round' },
  { x: 176, y: 598, s: 1.15, kind: 'round' },
  { x: 366, y: 600, s: 0.9, kind: 'pine' },
  { x: 440, y: 586, s: 1.05, kind: 'round' },
  { x: 506, y: 582, s: 0.92, kind: 'round' },
  { x: 584, y: 584, s: 0.92, kind: 'pine' },
  { x: 654, y: 594, s: 0.86, kind: 'round' },
  { x: 818, y: 630, s: 0.86, kind: 'pine' },
  { x: 882, y: 668, s: 0.74, kind: 'round' },
  { x: 1272, y: 630, s: 0.74, kind: 'pine' },
  { x: 1552, y: 620, s: 0.95, kind: 'pine' },
  { x: 1586, y: 620, s: 1.2, kind: 'round' },
];

const NEAR_TREES: ReadonlyArray<{
  x: number;
  y: number;
  s: number;
  kind: 'round' | 'pine';
}> = [
  { x: 26, y: 734, s: 1.25, kind: 'round' },
  { x: 104, y: 722, s: 0.9, kind: 'round' },
  { x: 322, y: 728, s: 0.82, kind: 'pine' },
  { x: 520, y: 726, s: 0.78, kind: 'pine' },
  { x: 690, y: 738, s: 0.68, kind: 'round' },
  { x: 840, y: 738, s: 0.62, kind: 'round' },
  { x: 1296, y: 736, s: 0.78, kind: 'pine' },
  { x: 1420, y: 726, s: 0.94, kind: 'round' },
  { x: 1520, y: 730, s: 1.05, kind: 'round' },
  { x: 1590, y: 728, s: 1.18, kind: 'pine' },
];

/** 草坡上的零星野花（像参考图里的白/黄/桃色小花点缀）。 */
const MID_FLOWERS: ReadonlyArray<readonly [number, number, number, string]> = [
  [120, 650, 2.2, '#fff7d6'],
  [152, 640, 1.8, '#ffe58f'],
  [206, 636, 2.4, '#ffd2c2'],
  [262, 642, 1.8, '#fff7d6'],
  [324, 628, 2.1, '#ffe58f'],
  [378, 616, 1.7, '#fff7d6'],
  [432, 606, 2.2, '#ffd2c2'],
  [578, 612, 1.9, '#fff7d6'],
  [626, 624, 2.2, '#ffe58f'],
  [704, 638, 1.8, '#fff7d6'],
  [772, 656, 2.1, '#ffd2c2'],
  [826, 666, 1.7, '#fff7d6'],
  [1282, 646, 2.0, '#ffe58f'],
  [1334, 632, 1.8, '#fff7d6'],
  [1392, 618, 2.2, '#ffd2c2'],
  [1462, 614, 1.8, '#fff7d6'],
  [1522, 622, 2.1, '#ffe58f'],
  [1564, 630, 1.7, '#fff7d6'],
];

const NEAR_FLOWERS: ReadonlyArray<readonly [number, number, number, string]> = [
  [74, 738, 2.0, '#fff7d6'],
  [192, 730, 1.7, '#ffe58f'],
  [362, 732, 2.0, '#ffd2c2'],
  [472, 728, 1.7, '#fff7d6'],
  [612, 736, 1.9, '#ffe58f'],
  [792, 740, 1.6, '#fff7d6'],
  [948, 732, 1.8, '#ffd2c2'],
  [1160, 734, 1.6, '#fff7d6'],
  [1372, 734, 1.9, '#ffe58f'],
  [1484, 726, 1.7, '#fff7d6'],
];

export function DefaultBackground({ style }: Props) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '');
  const rootRef = useRef<HTMLDivElement>(null);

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
        '--bg-sky-5': PALETTE.sky5,
        '--bg-sun-glow': PALETTE.sunGlow,
        '--bg-sun-soft': PALETTE.sunSoft,
        '--bg-horizon-warm': PALETTE.horizonWarm,
      }) as React.CSSProperties,
    [],
  );

  const farFill = `${uid}-far`;
  const farFacet = `${uid}-farfacet`;
  const farHaze = `${uid}-farhaze`;
  const distantHill = `${uid}-dhill`;
  const midFarFill = `${uid}-midfar`;
  const cliffFill = `${uid}-cliff`;
  const leftCliffFill = `${uid}-lcliff`;
  const waterfallFill = `${uid}-waterfall`;
  const riverFill = `${uid}-river`;
  const midHillFill = `${uid}-mid`;
  const nearHillFill = `${uid}-near`;

  return (
    <div ref={rootRef} className="ai00-default-bg" style={{ ...style, ...paletteStyle }} aria-hidden="true">
      <div className="ai00-default-bg__sun-glow" />

      <div className="ai00-default-bg__cloud ai00-default-bg__cloud--a">
        <CloudShape />
      </div>
      <div className="ai00-default-bg__cloud ai00-default-bg__cloud--b">
        <CloudShape />
      </div>
      <div className="ai00-default-bg__cloud ai00-default-bg__cloud--c">
        <CloudShape />
      </div>

      <svg
        className="ai00-default-bg__scene"
        viewBox="0 0 1600 800"
        preserveAspectRatio="none"
      >
        <defs>
          <linearGradient id={farFill} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#d2eef8" />
            <stop offset="45%" stopColor="#a3d4ea" />
            <stop offset="100%" stopColor="#78b3d4" />
          </linearGradient>
          <linearGradient id={farFacet} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#ffffff" stopOpacity="0.78" />
            <stop offset="100%" stopColor="#e7f7fc" stopOpacity="0.2" />
          </linearGradient>
          <linearGradient id={farHaze} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#e9f9fb" stopOpacity="0" />
            <stop offset="45%" stopColor="#e9f9fb" stopOpacity="0.55" />
            <stop offset="100%" stopColor="#e9f9fb" stopOpacity="0.85" />
          </linearGradient>
          <linearGradient id={distantHill} x1="0" y1="0" x2="0.12" y2="1">
            <stop offset="0%" stopColor="#a6dbab" />
            <stop offset="55%" stopColor="#7bc39c" />
            <stop offset="100%" stopColor="#5aa58a" />
          </linearGradient>
          <linearGradient id={midFarFill} x1="0" y1="0" x2="0.18" y2="1">
            <stop offset="0%" stopColor="#a8e18a" />
            <stop offset="48%" stopColor="#64bb7a" />
            <stop offset="100%" stopColor="#3a9573" />
          </linearGradient>
          <linearGradient id={cliffFill} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#f4ecd6" />
            <stop offset="55%" stopColor="#cabfa2" />
            <stop offset="100%" stopColor="#8f938c" />
          </linearGradient>
          <linearGradient id={leftCliffFill} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#f1e8cd" />
            <stop offset="58%" stopColor="#c7bda3" />
            <stop offset="100%" stopColor="#8d918b" />
          </linearGradient>
          <linearGradient id={waterfallFill} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#ffffff" />
            <stop offset="45%" stopColor="#c8f8fb" />
            <stop offset="100%" stopColor="#7be2ec" />
          </linearGradient>
          <linearGradient id={riverFill} x1="0" y1="0" x2="0.15" y2="1">
            <stop offset="0%" stopColor="#d6fdff" />
            <stop offset="38%" stopColor="#67dfe8" />
            <stop offset="100%" stopColor="#2bb9d3" />
          </linearGradient>
          <linearGradient id={midHillFill} x1="0" y1="0" x2="0.14" y2="1">
            <stop offset="0%" stopColor="#8edc74" />
            <stop offset="50%" stopColor="#4ba964" />
            <stop offset="100%" stopColor="#2a7c57" />
          </linearGradient>
          <linearGradient id={nearHillFill} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#55b86d" />
            <stop offset="55%" stopColor="#2c8559" />
            <stop offset="100%" stopColor="#155943" />
          </linearGradient>
        </defs>

        {/* ── 远景：淡蓝雪顶群山 ── */}
        <path d={FAR_RIDGE} fill={`url(#${farFill})`} />
        <path d={FAR_FACETS} fill={`url(#${farFacet})`} />
        <path d={FAR_CAPS} fill="#fffdf5" opacity="0.92" />
        <rect x="0" y="360" width="1600" height="260" fill={`url(#${farHaze})`} />

        {/* ── 远山腰的小城堡与山丘 ── */}
        <path d={DISTANT_HILL} fill={`url(#${distantHill})`} opacity="0.96" />
        <g transform="translate(524 400)">
          <rect x="-64" y="-34" width="128" height="34" fill="#eef3e4" />
          <rect x="0" y="-34" width="64" height="34" fill="#c3d6da" opacity="0.62" />
          <rect x="-60" y="-40" width="8" height="7" fill="#eef3e4" />
          <rect x="-44" y="-40" width="8" height="7" fill="#eef3e4" />
          <rect x="-28" y="-40" width="8" height="7" fill="#eef3e4" />
          <rect x="20" y="-40" width="8" height="7" fill="#c3d6da" />
          <rect x="36" y="-40" width="8" height="7" fill="#c3d6da" />
          <rect x="-74" y="-62" width="26" height="62" fill="#f5f8ea" />
          <rect x="-61" y="-62" width="13" height="62" fill="#c3d6da" opacity="0.55" />
          <polygon points="-80,-62 -61,-96 -42,-62" fill="#6b9ac2" />
          <polygon points="-80,-62 -61,-96 -61,-62" fill="#93c1df" />
          <line x1="-61" y1="-96" x2="-61" y2="-108" stroke="#5f7f96" strokeWidth="2" />
          <polygon points="-61,-108 -49,-104 -61,-100" fill="#f2a45c" />
          <rect x="48" y="-54" width="24" height="54" fill="#f5f8ea" />
          <rect x="60" y="-54" width="12" height="54" fill="#c3d6da" opacity="0.55" />
          <polygon points="41,-54 60,-86 79,-54" fill="#6b9ac2" />
          <polygon points="41,-54 60,-86 60,-54" fill="#93c1df" />
          <rect x="-28" y="-82" width="56" height="82" fill="#f7f9ee" />
          <rect x="0" y="-82" width="28" height="82" fill="#c3d6da" opacity="0.5" />
          <polygon points="-36,-82 0,-124 36,-82" fill="#5f8fb8" />
          <polygon points="-36,-82 0,-124 0,-82" fill="#88b8d8" />
          <line x1="0" y1="-124" x2="0" y2="-136" stroke="#5f7f96" strokeWidth="2" />
          <polygon points="0,-136 16,-130 0,-124" fill="#f2a45c" />
          <rect x="-10" y="-66" width="7" height="11" rx="3" fill="#ffe3a0" />
          <rect x="4" y="-66" width="6" height="9" rx="2" fill="#4e6f86" />
          <rect x="-58" y="-48" width="5" height="8" rx="2" fill="#ffe3a0" />
          <rect x="55" y="-40" width="5" height="8" rx="2" fill="#4e6f86" />
          <path d="M-10,0 v-16 a10,10 0 0 1 20,0 V0 Z" fill="#68869a" opacity="0.85" />
        </g>

        {/* ── 中远景：青绿山丘与瀑布崖壁 ── */}
        <path d={MID_FAR_HILL} fill={`url(#${midFarFill})`} />
        <path
          d="M58,540 C128,510 200,492 272,500 C220,522 150,544 86,562 Z"
          fill="#d9f49c"
          opacity="0.5"
        />
        <path
          d="M338,514 C402,492 468,476 538,484 C478,502 410,520 352,536 Z"
          fill="#d9f49c"
          opacity="0.45"
        />
        <path
          d="M858,502 C916,486 976,474 1034,480 C990,494 930,514 874,526 Z"
          fill="#d9f49c"
          opacity="0.4"
        />
        <path
          d="M1318,512 C1376,494 1438,482 1498,490 C1448,506 1388,522 1330,530 Z"
          fill="#d9f49c"
          opacity="0.45"
        />

        {MID_FAR_TREES.map((tree, i) =>
          tree.kind === 'round' ? (
            <RoundTree key={`mft-${i}`} x={tree.x} y={tree.y} s={tree.s} tones={DISTANT_TONES} />
          ) : (
            <PineTree key={`mft-${i}`} x={tree.x} y={tree.y} s={tree.s} tones={DISTANT_TONES} />
          ),
        )}

        <path d={LEFT_CLIFF} fill={`url(#${leftCliffFill})`} />
        <path d="M214,516 L252,532 L276,586 L240,586 L214,540 Z" fill="#707b7e" opacity="0.32" />
        <path d="M176,538 L214,516 L214,560 L186,584 Z" fill="#fff3d3" opacity="0.55" />
        <path d={LEFT_CLIFF_CAP} fill="#7ed070" />
        <path d="M186,530 C204,520 222,518 240,524 C224,530 204,532 186,530 Z" fill="#b9ea8d" opacity="0.8" />

        <path d={WATERFALL_CLIFF} fill={`url(#${cliffFill})`} />
        <path d="M1084,442 L1132,458 L1166,508 L1128,512 L1088,480 Z" fill="#6f7a7d" opacity="0.4" />
        <path d="M1034,474 L1084,442 L1086,486 L1054,520 L1020,522 Z" fill="#fff6da" opacity="0.62" />
        <path d="M1066,500 L1082,516 L1064,574 M1118,486 L1130,516 L1120,560" stroke="#8a8176" strokeWidth="2" opacity="0.35" fill="none" strokeLinecap="round" />
        <path
          d="M1028,524 C1052,516 1078,522 1102,514 M1042,488 C1056,483 1070,481 1084,473 M1128,544 C1140,540 1150,543 1158,550"
          stroke="#9c8d73"
          strokeWidth="2"
          opacity="0.3"
          fill="none"
          strokeLinecap="round"
        />
        <path d={WATERFALL_CLIFF_CAP} fill="#7fd170" />
        <path d="M1048,470 C1070,452 1098,444 1124,450 C1100,456 1072,464 1048,470 Z" fill="#b9ea8d" opacity="0.85" />
        <RoundTree x={1030} y={478} s={0.52} tones={DISTANT_TONES} />
        <PineTree x={1158} y={474} s={0.5} tones={DISTANT_TONES} />
        {/* 崖脚灌木，柔化石块边缘 */}
        <g fill="#3f9664">
          <circle cx="1012" cy="628" r="14" />
          <circle cx="1034" cy="633" r="10" />
          <circle cx="1152" cy="616" r="11" />
        </g>
        <g fill="#66ba7e">
          <circle cx="1006" cy="622" r="8" />
          <circle cx="1028" cy="627" r="6" />
          <circle cx="1148" cy="610" r="6" />
        </g>

        {/* 瀑布与溪流 */}
        <path
          d="M1090,466 L1112,466 C1118,520 1108,570 1124,636 L1076,636 C1088,574 1082,520 1090,466 Z"
          fill={`url(#${waterfallFill})`}
        />
        <g className="ai00-default-bg__waterfall-glint" fill="#ffffff" opacity="0.75">
          <path d="M1098,478 C1094,530 1098,582 1092,630 L1100,630 C1104,580 1100,530 1104,478 Z" />
          <path d="M1108,480 C1110,532 1106,584 1112,632 L1116,632 C1112,582 1116,530 1112,480 Z" opacity="0.6" />
        </g>
        <ellipse cx="1100" cy="640" rx="38" ry="10" fill="#e9feff" opacity="0.82" />
        <circle cx="1076" cy="636" r="5" fill="#f4ffff" opacity="0.85" />
        <circle cx="1124" cy="634" r="6" fill="#f4ffff" opacity="0.8" />

        <path d={RIVER} fill={`url(#${riverFill})`} />
        <path
          d="M110,700 C260,682 410,672 560,674 C710,676 850,670 980,656 C1030,650 1066,642 1092,638"
          fill="none"
          stroke="#ebffff"
          strokeWidth="3"
          opacity="0.65"
          strokeLinecap="round"
        />
        <g className="ai00-default-bg__water-glint" fill="#ffffff">
          <ellipse cx="1040" cy="660" rx="16" ry="2.2" opacity="0.8" />
          <ellipse cx="960" cy="676" rx="22" ry="2.4" opacity="0.7" />
          <ellipse cx="860" cy="686" rx="14" ry="2" opacity="0.75" />
          <ellipse cx="760" cy="680" rx="20" ry="2.2" opacity="0.65" />
          <ellipse cx="650" cy="686" rx="12" ry="1.8" opacity="0.7" />
          <ellipse cx="540" cy="682" rx="18" ry="2.2" opacity="0.6" />
          <ellipse cx="420" cy="690" rx="14" ry="2" opacity="0.65" />
          <ellipse cx="300" cy="702" rx="16" ry="2.2" opacity="0.55" />
          <ellipse cx="1150" cy="664" rx="10" ry="1.8" opacity="0.7" />
        </g>

        {/* ── 中景：草坡、小屋、风车与树丛 ── */}
        <path d={MID_HILL} fill={`url(#${midHillFill})`} />
        <path
          d="M96,614 C196,590 298,588 396,572 C328,600 232,624 138,638 Z"
          fill="#d9f08f"
          opacity="0.5"
        />
        <path
          d="M410,586 C482,568 556,558 628,562 C566,584 494,602 430,608 Z"
          fill="#d9f08f"
          opacity="0.42"
        />
        <path
          d="M1296,620 C1352,598 1416,584 1484,590 C1430,608 1370,626 1314,634 Z"
          fill="#d9f08f"
          opacity="0.42"
        />

        <Cottage x={300} y={598} s={1.0} />
        <Cottage x={1436} y={600} s={1.02} />
        <Cottage x={1506} y={606} s={0.88} mirror />
        <Windmill x={1344} y={592} s={0.96} />

        {MID_FLOWERS.map(([x, y, r, fill], i) => (
          <circle key={`mf-${i}`} cx={x} cy={y} r={r} fill={fill} opacity="0.9" />
        ))}

        {MID_TREES.map((tree, i) =>
          tree.kind === 'round' ? (
            <RoundTree key={`mt-${i}`} x={tree.x} y={tree.y} s={tree.s} tones={MID_TONES} />
          ) : (
            <PineTree key={`mt-${i}`} x={tree.x} y={tree.y} s={tree.s} tones={MID_TONES} />
          ),
        )}

        {/* ── 近景：与草地衔接的浓绿树丛 ── */}
        <path d={NEAR_HILL} fill={`url(#${nearHillFill})`} />
        <path
          d="M60,728 C150,712 240,712 330,720 C250,734 158,740 76,742 Z"
          fill="#8fd67a"
          opacity="0.4"
        />
        <path
          d="M1300,728 C1380,716 1460,712 1540,720 C1464,732 1382,738 1312,738 Z"
          fill="#8fd67a"
          opacity="0.4"
        />
        {NEAR_FLOWERS.map(([x, y, r, fill], i) => (
          <circle key={`nf-${i}`} cx={x} cy={y} r={r} fill={fill} opacity="0.85" />
        ))}
        {NEAR_TREES.map((tree, i) =>
          tree.kind === 'round' ? (
            <RoundTree key={`nt-${i}`} x={tree.x} y={tree.y} s={tree.s} tones={NEAR_TONES} />
          ) : (
            <PineTree key={`nt-${i}`} x={tree.x} y={tree.y} s={tree.s} tones={NEAR_TONES} />
          ),
        )}
      </svg>
    </div>
  );
}
