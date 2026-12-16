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
            sky: ['#68c8c2', '#c9ebcf', '#fff7ce'],
            water: ['#7ac6ac', '#b3ebcc', '#5db8aa'],
            fall: ['#9eeef9', '#47b9d9', '#dcffff'],
            stone: ['#e8cca1', '#9b9689', '#53616a', '#354657'],
            grass: ['#c8e784', '#88c975', '#549b72'],
            ridge: ['#299885', '#8acba6', '#d7edbd'],
            meadow: ['#d7e568', '#9ec953', '#57a566'],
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
        <path fill="#a0d6c7" d="M0 488L180 301L398 412L619 248L923 467L1290 272L1600 450V680H0Z" />
        <path fill="#fff9ee" d="M475 355L619 248L763 352L663 304L691 341L634 295L627 327L615 289L560 339L584 300Z" />
        <path fill={paint('ridge')} d="M0 377Q139 290 318 155Q542 373 855 515L1190 544H0Z" />
        <path fill="#fffaf0" d="M102 306Q199 247 318 155Q411 245 521 325L408 264L467 329L366 248L406 329L331 239L321 290L310 236L236 330L271 252L184 309L223 266Z" />
        <path fill="#e5e7de" d="M102 306Q199 247 318 155L310 236L277 263L296 216L184 309L223 266Z" />
        <path fill="#68b798" d="M0 351Q149 246 214 312T404 394Q527 318 643 409T884 515L1309 351L1600 328V626H0Z" />
        <path fill={paint('ridge')} d="M1600 231Q1493 258 1385 350T1175 370Q1080 327 943 445T713 529H1600Z" />
        <ellipse cx="777" cy="518" rx="896" ry="128" fill={paint('mist')} />
        <path fill="#27866f" d="M0 260C190 302 232 448 358 427S599 529 838 535H0ZM1600 284C1401 355 1443 438 1188 485L1367 583H1600Z" />
        <path fill="#56aa76" d="M0 327Q151 329 277 422T701 535H0ZM1600 308Q1510 385 1350 466L1600 415Z" />
        <path fill={paint('meadow')} d="M0 401Q205 369 432 481Q542 537 863 526L1600 451V900H0Z" />
        <path fill="#328963" d="M0 437Q148 372 344 480Q461 541 635 540C284 559 234 454 0 484Z" />
        <path fill="#81bb59" d="M0 464Q156 422 348 519L693 571H0Z" />
        <path fill="#bde9cc" d="M788 526C711 534 866 537 772 545S658 563 780 569Q915 578 809 606L995 616Q888 596 934 580T811 555Q728 553 812 544T788 526" />

        {/* 山口、两级落差与潭面共用同一条水线。 */}
        <g transform="translate(1090 490) scale(.72)">
          <path fill="#6cab87" d="M-405 132Q-273 -95 -102 -111Q64 -129 196 -80L433 125V174H-405Z" />
          {scatter(32, 95).map(({ i, a, b }) =>
            stamp('fir', -325 + i * 21, -61 + Math.abs(i - 15) * 6 + a * 25, .38 + b * .58, i))}
          {scatter(11, 28).map(({ i, a }) =>
            stamp('rock', -321 + i * 64, 78, 1.17 + a * .13 - Math.abs(i - 5) * .13, i))}
          {stamp('house', 145, -75, .49)}
          {stamp('house', 200, -57, .35)}
          {stamp('fir', -121, -68, 1.07)}
          <path fill={paint('water')} d="M83 -128Q-37 -128 -27 -109H51Q21 -119 83 -128Z" />
          <Cascade id={id} x={12} y={-112} scale={.6} />
          <ellipse cy="0" rx="87" ry="7" fill="#b8f4f1" />
          {scatter(12, 32).map(({ i, a }) =>
            stamp('rock', i < 6 ? -110 - i * 55 : 110 + (i - 6) * 55, 182, 1.23 + a * .19 - (i % 6) * .14, i))}
          <path fill={paint('water')} d="M-268 189Q-94 147 124 163T274 205L-258 222Z" />
          {[-1, 1].map(side => (
            <g key={side} transform={`scale(${side} 1)`}>
              {stamp('fir', 220, 76, 1.18)}
              {stamp('fir', 166, 113, .86)}
              {stamp('leaves', 148, 158, .52)}
              {stamp('leaves', 217, 150, .73)}
            </g>
          ))}
        </g>
        <path fill={paint('meadow')} d="M0 480Q181 413 438 531Q533 562 780 556Q947 582 968 620L1600 530V900H0Z" />
        <path fill="#509f65" d="M0 519Q158 429 405 540Q274 510 212 540L0 593Z" />
        <path fill="#c3dd69" d="M0 560Q204 477 377 542T713 599L0 691Z" />
        <path fill={paint('grass')} d="M1600 418C1475 431 1406 581 1202 588L1206 677H1600Z" />
        <path fill="#408f60" d="M1600 494Q1461 520 1411 571T1170 656H1600Z" />

        {/* 远处细流与右岸瀑布在谷底汇合，再向近处舒展。 */}
        <path fill={paint('water')} d="M790 551
          C921 570 545 557 614 592C659 615 914 604 776 637
          C666 663 333 635 -10 702V821H1454
          C1245 745 701 713 911 683C1008 669 1302 677 1290 617
          Q1196 578 1050 598C908 619 905 582 756 582
          C683 582 888 565 811 551Z" />
        <path fill="#e9fff1" opacity=".71" d="M807 554C880 567 627 580 702 586C964 609 1022 628 867 656C681 690 566 687 334 769L879 765C711 713 723 689 891 663C1077 634 951 602 722 585C683 580 895 566 807 554" />
        <g fill="none" stroke="#efffff" strokeLinecap="round">
          <path strokeWidth="2" opacity=".72" d="M623 592Q630 603 763 606M1235 650Q1170 664 958 670M717 654Q253 670 102 701" />
          <path className="valley-current" strokeWidth="2" strokeDasharray="9 36 4 47"
            d="M1090 626C1070 654 875 635 790 670S810 723 930 753" />
          <path className="valley-current" strokeWidth="2" strokeDasharray="3 54 14 25"
            d="M770 567Q507 591 744 600T734 662Q315 693 226 738" />
        </g>
        <g transform="translate(1090 490) scale(.72)">
          <Cascade id={id} x={0} y={-7} scale={1} />
        </g>
        <g opacity=".19" transform="translate(0 984) scale(1 -.59)">
          {stamp('leaves', 1212, 620, .42)}
          {stamp('leaves', 978, 622, .34)}
        </g>
        {scatter(56, 561).map(({ i, a, b }) => (
          <ellipse key={i} cx={991 + a * 241} cy={626 + b * 24} rx={2 + a * 12} ry="1.3" fill="#efffff" opacity=".72" />
        ))}
        <path fill={paint('meadow')} d="M0 586Q290 521 541 598Q591 615 721 618Q696 638 451 647Q211 652 0 714ZM1600 542Q1452 602 1330 622Q1310 663 994 680Q748 696 1288 752H1600Z" />
        <path fill="#6aad55" d="M0 597Q265 528 482 621Q334 593 0 671ZM1600 584Q1360 681 999 689Q1240 663 1600 697Z" />
        {scatter(28, 487).map(({ i, a, b }) =>
          stamp('fir', i < 14 ? a * 307 : 1320 + a * 300, i < 14 ? 549 + a * 13 : 595 - a * 87, .26 + b * .61, i))}
        {stamp('leaves', 1254, 602, .49)}
        {stamp('leaves', 1293, 596, .34)}
        <path fill={paint('grass')} d="M0 677Q194 722 387 732T798 728Q992 705 1238 720T1600 638V900H0Z" />
        <path fill="#549e67" d="M0 722Q274 688 498 757T1080 761T1600 703V900H0Z" />
      </svg>
    </div>
  );
}
