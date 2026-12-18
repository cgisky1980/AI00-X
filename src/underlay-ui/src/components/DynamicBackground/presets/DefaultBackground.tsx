import { useEffect, useId, useRef, useState, type CSSProperties } from 'react';
import { celestialPosition } from '../../landscape/celestialPositions';
import './DefaultBackground.css';

// 固定散点让树冠、岩缝和草甸在切换窗口时保持原位。
function scatter(count: number, seed: number) {
  const next = () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
  return Array.from({ length: count }, (_, i) => ({ i, a: next(), b: next(), c: next() }));
}

function Cascade({ id, transform }: { id: string; transform: string }) {
  return (
    <g transform={transform}>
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

// 与前景日月共用高度角，在地平线两侧约 90 分钟内平滑过渡。
function nightAmount() {
  const { isDay, elevation } = celestialPosition(new Date());
  const t = Math.max(0, Math.min(1, .5 + (isDay ? -1 : 1) * elevation * 1.3));
  return t * t * (3 - 2 * t);
}

// 星点限制在两套山线及云朵横移范围以上，避免夜间透过半透明山体。
const stars = scatter(180, 783).map(({ i, a, b, c }) => ({
  i, x: 1600 * a, y: 245 * b, size: c,
}));

export function DefaultBackground({ style, cliff = false }: { style: CSSProperties; cliff?: boolean }) {
  const id = useId().replace(/[^a-zA-Z0-9]/g, '');
  const root = useRef<HTMLDivElement>(null);
  const [night, setNight] = useState(nightAmount);
  useEffect(() => {
    const el = root.current;
    let timer: number | undefined;
    const update = () => setNight(nightAmount());
    const sync = () => {
      el?.classList.toggle('is-idle', document.hidden);
      window.clearInterval(timer);
      if (!document.hidden) {
        update();
        timer = window.setInterval(update, 30000);
      }
    };
    sync();
    document.addEventListener('visibilitychange', sync);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', sync);
    };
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
            midnight: ['#081631', '#20406a', '#42618a', '#112744', '#061a30'],
            sky: cliff ? ['#359edc', '#d5eff5', '#fff4ce'] : ['#68c8c2', '#c9ebcf', '#fff7ce'],
            water: cliff ? ['#c9f5fb', '#50b9bc', '#287987'] : ['#7ac6ac', '#b3ebcc', '#5db8aa'],
            fall: ['#9eeef9', '#47b9d9', '#dcffff'],
            stone: cliff ? ['#55886c', '#7b9483', '#426775', '#94b7ac'] : ['#e8cca1', '#9b9689', '#53616a', '#354657'],
            grass: ['#c8e784', '#88c975', '#549b72'],
            ridge: cliff ? ['#44898b', '#8bc3b0', '#f4f4ce'] : ['#299885', '#8acba6', '#d7edbd'],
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
          <g id={id + '-grove'}>
            <path fill="#164f46" d="M-74 4Q-82 -21 -57 -25Q-57 -51 -28 -48Q-9 -78 14 -53Q51 -61 51 -30Q83 -27 72 2Q24 20 -74 4" />
            {scatter(39, 928).map(({ i, a, b, c }) => {
              const x = a * 135 - 68;
              const y = Math.abs(x) * .48 - b * 37 - 21;
              return (
                <path key={i} transform={`translate(${x} ${y}) scale(${.5 + c * .65})`}
                  fill={b > .82 ? '#91bb4e' : b > .48 ? '#478c49' : '#226c4d'}
                  d="M-24 4Q-29 -4 -19 -7Q-17 -18 -7 -12Q-1 -24 9 -14Q21 -16 19 -7Q31 -3 23 6L12 4L8 10L-5 5L-13 9Z" />
              );
            })}
          </g>
          <g id={id + '-oak'}>
            <path fill="#423e30" d="M-8 0L-4 -54L-42 -97L-9 -72L-19 -118L0 -80L18 -136L9 -70L44 -104L6 -52L9 0Z" />
            {stamp('grove', -35, -87, .57)}
            {stamp('grove', 36, -93, .5)}
            {stamp('grove', 0, -121, .75)}
          </g>
          <g id={id + '-cloud'}>
            {scatter(62, 75).map(({ i, a, b, c }) => (
              <circle key={i} cx={a * 400} cy={-Math.sin(a * Math.PI) * b * 99} r={15 + c * 36} fill="#fffdf5" />
            ))}
            <path fill="#d7ecf6" d="M-26 22Q20 -29 92 -8Q119 -81 191 -39Q262 -94 320 -25Q384 -39 435 22L415 57H0Z" />
          </g>
          <g id={id + '-boulder'}>
            <path fill="#354e50" d="M-33 0L-29 -16L-8 -24L21 -20L34 -4L22 2Z" />
            <path fill="#a3c757" d="M-34 -7L-31 -19L-8 -27L19 -23L29 -14L12 -15L4 -9L-15 -13Z" />
          </g>
          <g id={id + '-house'}>
            <ellipse cy="1" rx="74" ry="9" fill="#345e43" opacity=".45" />
            <path fill="#885637" d="M-58 0V-48L22 -83L62 -45V0Z" />
            <path fill="#ffdfa1" d="M-54 -4V-43H5V-4Z" />
            <path fill="#c39158" d="M10 -4V-46L32 -75L58 -42V-4Z" />
            <path fill="#674332" d="M-36 -65V-90H-21V-65ZM-46 -4V-34H-28V-4ZM-21 -14V-33H-3V-14ZM24 -7V-36H43V-7Z" />
            <path fill="#ffcf69" d="M-18 -30H-5V-17H-18ZM27 -33H40V-14H27Z" />
            <path fill="#5c392b" d="M-76 -39L-41 -84L33 -90L75 -40L61 -43L32 -72L11 -39Z" />
            <path fill="#cc7437" d="M-77 -47Q-57 -63 -40 -88L34 -92Q50 -66 76 -44L65 -45L32 -82L6 -47Z" />
            <path fill="none" stroke="#fbc36b" strokeWidth="4" d="M-46 -85L34 -92L66 -53M-64 -59L10 -63M-54 -73L19 -77" />
            <path stroke="#70452d" strokeWidth="3" d="M-12 -32V-16M34 -35V-12M25 -24H42M-52 -40V0M3 -40V0" />
          </g>
        </defs>
        <rect width="1600" height="900" fill={paint('midnight')} />
        <rect width="1600" height="900" fill={paint('sky')} opacity={1 - night} />
        <g fill="#fff9dc" opacity={night * night}>
          {stars.map(({ i, x, y, size }) => {
            const ceiling = cliff
              ? (x < 785 ? 67 : x < 890 ? 225 : 84)
              : (x < 555 ? 151 : x < 1000 ? 238 : 118);
            return y < ceiling && (
              <circle key={i} cx={x} cy={y} r={.75 + size ** 4 * 1.65} opacity={.46 + size * .54} />
            );
          })}
        </g>
        <g opacity={1 - night * .78}>
        {cliff ? (
          <>
            <g className="valley-clouds">
              {stamp('cloud', 103, 212, 1.28)}
              {stamp('cloud', 506, 303, .64)}
              {stamp('cloud', 1016, 180, .62)}
            </g>
            <path fill="#b0d7df" d="M0 247L187 157L334 264L436 234L516 331L644 280L748 364L806 341L917 390L1288 233L1600 308V616H0Z" />
            <path fill={paint('ridge')} d="M0 239L273 207L331 254L377 255L480 341L555 327L698 419L812 353L862 347L972 273L1498 226V604H0Z" />
            <path fill="#378489" opacity=".56" d="M0 302L261 283L353 353L426 340L570 429L639 431L803 520H0Z" />

            {/* 崖顶向山口逐级降低，沿岩层叠加受光面与植被。 */}
            <path fill={paint('stone')} d="M708 521L812 373L873 345L923 257L1006 245L1049 220L1146 210L1230 151L1338 158L1446 88L1600 111V602H708Z" />
            {scatter(126, 92).map(({ i, a, b, c }) => {
              const x = 805 + a * 830;
              const y = 223 + Math.max(0, 935 - x) * .94 - (x - 1080) * .28 + b * 58;
              return (
                <g key={i} transform={`translate(${x} ${y}) skewX(-10) scale(${.45 + b} ${.6 + c})`}>
                  <path fill={i % 3 ? '#315868' : '#fff0c8'} opacity={.16 + c * .37}
                    d="M-18 0L14 -18L25 51L14 42L5 150L-1 103L-10 127L-4 34Z" />
                  <path fill="#ffedcc" opacity=".49" d="M-18 3L-7 -9L-12 52L-20 83Z" />
                </g>
              );
            })}
            {scatter(65, 374).map(({ i, a, b }) => {
              const x = 808 + i * 13;
              const y = 232 + Math.max(0, 935 - x) * .94 - (x - 1080) * .28;
              return (x < 1037 || x > 1154) && stamp('grove', x, y + a * 22, .21 + b * .32, i);
            })}
            <ellipse cx="926" cy="497" rx="476" ry="170" fill={paint('mist')} />
            <path fill={paint('water')} d="M740 570Q1008 465 1256 532L1209 603H733Z" />
            <Cascade id={id} transform="translate(1095 221) skewX(-8) scale(.88 1.65)" />
            <ellipse className="valley-fog" cx="1007" cy="492" rx="264" ry="76" fill={paint('mist')} />
            <path fill="#458968" d="M0 202Q110 128 202 257T387 342L556 460L731 480L958 555L0 650ZM1600 246Q1400 218 1283 381T1124 479L1008 565H1600Z" />
            {scatter(96, 871).map(({ i, a, b, c }) => {
              const x = i < 62 ? a * 919 : 1106 + a * 526;
              const y = x < 1000 ? 191 + x * .41 : 500 - (x - 1100) * .48;
              return stamp('grove', x, y + b * 64, .36 + c * .65, i);
            })}
            <ellipse cx="844" cy="507" rx="439" ry="104" fill={paint('mist')} opacity=".65" />
            <path fill={paint('meadow')} d="M0 454Q271 389 539 498T995 559Q1190 562 1600 413V900H0Z" />
            <path fill="#4b8d4e" d="M0 364Q130 276 322 420T797 570Q568 591 378 523T0 562ZM1600 391Q1490 421 1409 473L1137 564L1600 513Z" />

            {/* 溪流从雾潭绕过浅滩，近岸由桌宠层遮接。 */}
            <path fill={paint('water')} d="M1021 525C922 538 1037 545 955 557S708 575 792 598S1021 630 783 651Q482 669 306 790H1175Q814 714 945 680C1174 604 669 607 929 573Q1051 551 1083 525Z" />
            <path fill="#d7f8ff" opacity=".75" d="M1036 530Q969 542 1003 545C1027 555 708 576 815 597S1061 645 832 663Q618 681 517 764L738 762Q670 717 858 676C1111 619 792 609 830 589S1040 562 1036 530" />
            <g stroke="#f1ffff" fill="none" strokeLinecap="round">
              <path className="valley-current" strokeWidth="3" strokeDasharray="12 31 5 48"
                d="M1044 523C938 559 1075 549 927 565S755 590 894 609S1008 653 822 669T555 755" />
              <path className="valley-current" strokeWidth="2" strokeDasharray="34 11 6 45"
                d="M804 598C995 625 968 645 763 660Q563 677 439 755" />
            </g>
            <path fill="#427747" d="M0 552Q257 466 497 588Q541 618 773 635L438 690H0ZM1600 540Q1376 530 1037 651L1600 631Z" />
            <path fill={paint('meadow')} d="M1600 477Q1347 497 1127 570L963 605Q1062 625 1190 601T1600 577Z" />
            {stamp('oak', 1365, 551, .97)}
            {stamp('oak', 1436, 539, .68)}
            {stamp('house', 1243, 570, .86)}
            {stamp('grove', 1313, 566, .4)}
            {stamp('grove', 1174, 572, .32)}
            {[[781, 593, .33], [894, 587, .42], [957, 623, .56], [756, 655, .62], [914, 687, .83], [603, 689, .92]].map(([x, y, s], i) =>
              stamp('boulder', x, y, s, i))}
            {stamp('oak', 145, 531, 1.18)}
            {stamp('oak', 243, 563, .81)}
            {stamp('oak', 85, 553, .69)}
            {scatter(54, 66).map(({ i, a, b, c }) => {
              const x = i < 31 ? a * 685 : 1054 + a * 562;
              return stamp('grove', x, (i < 31 ? 476 + x * .25 : 673 - (x - 1054) * .16) + b * 46, .39 + c * .63, i);
            })}
            <path fill={paint('grass')} d="M0 564Q303 672 467 679T734 751L1004 737Q1442 588 1600 618V900H0Z" />
            <path fill="#489860" d="M0 683Q396 788 809 746T1600 679V900H0Z" />
          </>
        ) : (
          <>
            <ellipse cx="301" cy="182" rx="482" ry="275" fill={paint('mist')} opacity={.55 * (1 - night)} />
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
              {stamp('house', 153, -74, .64)}
              {stamp('fir', -121, -68, 1.07)}
              <path fill={paint('water')} d="M83 -128Q-37 -128 -27 -109H51Q21 -119 83 -128Z" />
              <Cascade id={id} transform="translate(12 -112) scale(.6)" />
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
              <Cascade id={id} transform="translate(0 -7)" />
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
          </>
        )}
        </g>
      </svg>
    </div>
  );
}
