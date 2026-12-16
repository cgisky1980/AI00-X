import { useEffect, useId, useRef, type CSSProperties } from 'react';
import './DefaultBackground.css';

// 固定散点让树冠、岩缝和草甸在切换窗口时保持原位。
function scatter(count: number, seed: number) {
  const next = () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
  return Array.from({ length: count }, (_, i) => ({ i, a: next(), b: next(), c: next() }));
}

function Cascade({ id, x, y, scale }: { id: string; x: number; y: number; scale: number }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${scale})`}>
      <path fill={`url(#${id}-fall)`} d="M-57 0 Q-68 4 -70 45 T-89 182 H88 Q73 150 68 60 T49 0Z" />
      <path fill="#efffff" d="M-65 11 Q-61 -8 48 -3 Q61 -2 65 28 L50 6 L44 52 L40 5 L24 8 L21 27 L16 4 L-16 7 L-25 72 L-27 5 L-48 9 L-57 40 L-55 6Z" />
      <g fill="none" strokeLinecap="round" stroke="#f5ffff">
        {scatter(19, 35).map(({ i, a, b, c }) => {
          const dx = (i - 9) * 6.4;
          return (
            <path key={i} d={`M${dx} 5 q${dx * .16} 8 ${dx * .19} 68 t${dx * .26} 107`}
              strokeWidth={1 + a * 6} opacity={.35 + b * .65}
              strokeDasharray={`${10 + c * 34} ${62 - c * 34}`}
              className="valley-jet" style={{ animationDuration: `${.33 + b * .24}s`, animationDelay: `-${a}s` }} />
          );
        })}
      </g>
      <ellipse cy="181" rx="116" ry="12" fill="#ceffff" />
      <ellipse cy="187" rx="97" ry="10" fill="none" stroke="#fff" strokeWidth="2" className="valley-ring" />
      <g fill="#f1ffff">
        {scatter(34, 37).map(({ i, a, b, c }) => (
          <circle key={i} cx={a * 191 - 95} cy={174 - b * 9} r={6 + c * 13} />
        ))}
        <g className="valley-mist">
          {scatter(48, 73).map(({ i, a, b, c }) => (
            <circle key={i} cx={a * 224 - 112} cy={169 - b * 37} r={1 + c * 3} />
          ))}
        </g>
      </g>
      <ellipse cy="161" rx="164" ry="78" fill={`url(#${id}-mist)`} />
    </g>
  );
}

export function DefaultBackground({ style }: { style: CSSProperties }) {
  const id = useId().replace(/[^a-zA-Z0-9]/g, '');
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = root.current;
    const sync = () => el?.classList.toggle('is-idle', document.hidden);
    sync();
    document.addEventListener('visibilitychange', sync);
    return () => document.removeEventListener('visibilitychange', sync);
  }, []);

  const paint = (name: string) => `url(#${id}-${name})`;
  const stamp = (name: string, x: number, y: number, s = 1, key = 0) => (
    <use key={key} href={`#${id}-${name}`} transform={`translate(${x} ${y}) scale(${s})`} />
  );

  return (
    <div ref={root} className="ai00-default-bg" style={style} aria-hidden="true">
      <svg viewBox="0 0 1600 900" preserveAspectRatio="none">
        <defs>
          {Object.entries({
            sky: ['#50afe0', '#a5e3f6', '#fff9dc'],
            water: ['#56baba', '#96e6dc', '#58b7bf'],
            fall: ['#9eeef9', '#47b9d9', '#dcffff'],
            stone: ['#e8cca1', '#9b9689', '#53616a', '#354657'],
            grass: ['#c8e784', '#88c975', '#549b72'],
            pine: ['#97c76a', '#318572', '#154554'],
          }).map(([name, colors]) => (
            <linearGradient key={name} id={id + '-' + name} x2="0" y2="1">
              {colors.map((color, i) => <stop key={color} offset={i / (colors.length - 1)} stopColor={color} />)}
            </linearGradient>
          ))}
          <radialGradient id={id + '-mist'}>
            <stop stopColor="#fff" stopOpacity=".84" />
            <stop offset="1" stopColor="#fff" stopOpacity="0" />
          </radialGradient>
          <g id={id + '-fir'}>
            <path stroke="#534643" strokeWidth="6" d="M0 0V-95" />
            <g fill={paint('pine')}>
              {[0, 1, 2, 3, 4].map(i => (
                <g key={i} transform={`translate(0 ${-82 + i * 17}) scale(${.48 + i * .14})`}>
                  <path d="M0 -52 Q-10 -22 -24 -13 L-17 -14 L-35 0 L-16 -4 L-20 3 L0 -4 L19 4 L16 -3 L36 0 L18 -16 L24 -14 Q8 -30 0 -52" />
                  <path fill="#164655" opacity=".55" d="M0 -41 L3 -17 L-6 -10 L4 -11 L0 -4 L19 4 L16 -3 L36 0 L18 -16 L24 -14Z" />
                </g>
              ))}
            </g>
          </g>
          <g id={id + '-leaves'}>
            {['#103e41', '#1a6350', '#3d8a49', '#85b740', '#c5de58'].map((fill, j) => (
              <g key={fill} fill={fill} transform={`translate(${-j * 5} ${-j * 10}) scale(${1 - j * .115})`}>
                <ellipse rx="63" ry="38" />
                {scatter(19, 336 + j).map(({ i, a, b, c }) => (
                  <path key={i} transform={`translate(${Math.cos(a * 6.28) * (51 + b * 16)} ${Math.sin(a * 6.28) * 35}) rotate(${a * 360}) scale(${.4 + c})`}
                    d="M-14 0Q-6 -14 5 -7L12 -12L10 -4L20 -3Q12 9 3 6Q-6 12 -14 0" />
                ))}
              </g>
            ))}
          </g>
          <g id={id + '-rock'}>
            <path fill={paint('stone')} d="M-48 0L-43 -116L-24 -156L19 -161L45 -134L51 -21L30 0Z" />
            <path fill="#faf0cd" opacity=".65" d="M-48 0L-43 -116L-24 -156L5 -151L-15 -126L-21 -82L-32 -91Z" />
            <path fill="#39495b" opacity=".6" d="M19 -161L45 -134L51 -21L30 0H7L26 -48L18 -76L32 -104Z" />
            <path fill="#565359" d="M-16 -141L-10 -101L-19 -70L-13 -104ZM34 -93L1 -66L17 -83Z" />
            <path fill={paint('grass')} d="M-50 -129L-42 -156Q-9 -177 33 -158L51 -134L36 -141L30 -122L23 -140L6 -136L-6 -111L-10 -136L-27 -139Z" />
            {stamp('leaves', 32, -148, .28)}
          </g>
          <g id={id + '-house'}>
            <path fill="#794431" d="M-54 0V-56L-19 -95L54 -60V0Z" />
            <path fill="#ffedbb" d="M-49 -4V-56L-20 -88L8 -56V-4ZM14 -4V-51H49V-4Z" />
            <path fill="#ad7a54" d="M20 -78V-110H34V-73Z" />
            <path fill="#bc4932" stroke="#773a30" strokeWidth="4" d="M-65 -51L-21 -105L33 -99L67 -54H11L-20 -90L-57 -48Z" />
            <path stroke="#ffae58" strokeWidth="4" fill="none" d="M-63 -54L-21 -105L33 -99M-9 -91H38M2 -76H50M10 -64H58" />
            <path fill="#364354" d="M-30 0V-28Q-20 -40 -10 -28V0ZM-29 -49V-65H-12V-49ZM22 -20V-39H40V-20Z" />
            <path stroke="#965533" strokeWidth="4" d="M-52 -42H53M-20 -70V-43M31 -40V-20" />
          </g>
        </defs>

        <rect width="1600" height="900" fill={paint('sky')} />
        <ellipse cx="301" cy="182" rx="482" ry="275" fill={paint('mist')} opacity=".55" />
        <g className="valley-clouds" fill="#fff" opacity=".5">
          <path d="M-80 257Q45 228 93 233Q158 179 218 225Q255 209 294 241L460 257Z" />
          <path d="M1130 186L1237 170Q1278 149 1300 157Q1350 97 1418 159Q1456 152 1499 177L1650 186Z" />
        </g>
        {/* 中央留给桌面组件，山线在两侧抬高。 */}
        <path fill="#b3dce8" d="M0 427L139 334L191 358L295 282L380 351L414 338L599 446L693 417L813 475L1003 376L1080 401L1266 294L1342 353L1374 336L1600 458V720H0Z" />
        <path fill="#edf9f8" d="M234 327L295 282L361 336L312 313L303 327L282 305ZM1204 330L1266 294L1321 337L1269 312L1255 325L1243 317Z" />
        <path fill="#8ac4d5" d="M0 350L100 407L156 396L311 489L504 377L563 432L599 419L752 504L850 422L959 477L1190 394L1225 409L1473 327L1600 404V720H0Z" />
        <ellipse cx="780" cy="512" rx="1170" ry="131" fill={paint('mist')} />
        <path fill="#80bfae" d="M0 483Q168 389 388 498T809 513T1253 484T1600 464V800H0Z" />
        <path fill="#75b498" d="M0 506Q250 612 490 516T902 548T1318 531T1600 494V900H0Z" />

        {/* 山谷收在右侧，溪流在前景草坡后隐去。 */}
        <g transform="translate(1056 549) scale(.395)">
          <path fill="#6cab87" d="M-545 67Q-273 -95 -102 -111Q64 -129 196 -80L514 97Z" />
          {scatter(32, 95).map(({ i, a, b }) =>
            stamp('fir', -325 + i * 21, -61 + Math.abs(i - 15) * 6 + a * 25, .38 + b * .58, i))}
          {scatter(11, 28).map(({ i, a }) =>
            stamp('rock', -321 + i * 64, 78, 1.1 + a * .13 - Math.abs(i - 5) * .13, i))}
          {stamp('house', 142, -64, .57)}
          {stamp('house', 200, -43, .38)}
          {stamp('fir', -121, -68, 1.07)}
          <Cascade id={id} x={12} y={-112} scale={.6} />
          <ellipse cy="0" rx="87" ry="7" fill="#b8f4f1" />
          {scatter(12, 32).map(({ i, a }) =>
            stamp('rock', i < 6 ? -110 - i * 55 : 110 + (i - 6) * 55, 182, 1.23 + a * .19 - (i % 6) * .14, i))}
          <path fill={paint('water')} d="M-278 176Q0 147 267 180Q352 207 44 221T-23 313H-395Q-484 251 -90 212T-278 176" />
          <Cascade id={id} x={0} y={-7} scale={1} />
          <path className="valley-current" fill="none" stroke="#efffff" strokeWidth="3" strokeDasharray="38 12 6 40"
            d="M46 187Q304 188 -59 221T-244 286" />
          {[-1, 1].map(side => (
            <g key={side} transform={`scale(${side} 1)`}>
              {stamp('fir', 220, 76, 1.18)}
              {stamp('fir', 166, 113, .86)}
              {stamp('leaves', 148, 158, .52)}
              {stamp('leaves', 217, 150, .73)}
            </g>
          ))}
        </g>
        <path fill={paint('grass')} d="M0 537Q192 441 477 564C677 650 752 481 944 627L975 648L839 710H0ZM1600 497Q1425 485 1235 585Q1190 580 1128 627L1140 651L1240 720H1600Z" />
        <path fill="#83c77e" d="M0 611Q166 521 407 605T842 665T1216 681T1600 581V900H0Z" />
        <path fill="#65af78" d="M0 648Q222 602 471 674T977 701T1600 649V900H0Z" />
        {[44, 268, 336, 645, 1254, 1510].map((x, index) => (
          <g key={x} opacity=".74">
            {scatter(7, 674 + index).map(({ i, a, b }) =>
              stamp('fir', x + a * 129, 658 + 72 * Math.sin(x / 490) + b * 10, .26 + a * b * .59, i))}
          </g>
        ))}
        <path fill="#529d70" d="M0 640Q343 668 638 717T1198 710T1600 635V900H0Z" />

      </svg>
    </div>
  );
}
