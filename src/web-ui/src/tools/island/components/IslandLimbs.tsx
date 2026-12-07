import './IslandLimbs.scss'

/**
 * 岛的手脚装饰（纯 SVG，pointer-events: none）。
 *
 * L1：四角小手/小脚；L2/L3：左右侧边双手 + 底边双脚。
 * 根部贴着岛轮廓，视觉上像是从壳里伸出来；不参与点击命中。
 */
export function IslandLimbs({ level, attention, mood }: {
  level: 1 | 2 | 3
  attention: boolean
  mood: 'idle' | 'listening' | 'speaking' | 'curious' | 'processing' | 'pleased' | 'concerned' | 'calm'
}) {
  return (
    <svg
      className={`island-limbs island-limbs--l${level}`}
      data-attention={attention || undefined}
      data-mood={mood}
      aria-hidden="true"
    >
      {level === 1 ? (
        <>
          <svg width="1" height="1"><path d="M18 16L4 2" /></svg>
          <svg x="100%" width="1" height="1"><path d="M-18 16L-4 2" /></svg>
          <svg y="100%" width="1" height="1"><path d="M18 -16L4 -2" /></svg>
          <svg x="100%" y="100%" width="1" height="1"><path d="M-18 -16L-4 -2" /></svg>
        </>
      ) : (
        <>
          <svg y="48%" width="1" height="1"><path className="island-limbs__left" d="M4 -2Q-4 0 -12 13" /></svg>
          <svg x="100%" y="48%" width="1" height="1"><g className="island-limbs__right"><path d="M-4 -2Q4 0 12 13" /></g></svg>
          <svg x="32%" y="100%" width="1" height="1"><path d="M0 -4Q0 7 -4 14" /></svg>
          <svg x="68%" y="100%" width="1" height="1"><path d="M0 -4Q0 7 4 14" /></svg>
        </>
      )}
    </svg>
  )
}
