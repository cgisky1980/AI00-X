import { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { IslandGestureLayer } from '../tools/island/components/IslandGestureLayer'
import { IslandEyes } from '../tools/island/components/activities/IslandEyes'
import {
  compactGestures,
  dragGestures,
  islandGestures,
  L3_IDLE_POOL,
  L3_LISTENING_POOL,
  L3_PROCESSING_POOL,
  L3_SPEAKING_POOLS,
  type IslandGesture,
} from '../tools/island/store/islandGestures'
import {
  getTimelineTiming,
  sampleGestureTimeline,
  type SampledPhase,
} from '../tools/island/store/islandGestureTimeline'
import '../tools/island/components/DynamicIsland.scss'
import '../tools/island/components/IslandLimbs.scss'
import './gesture-player.scss'

const FEATURED_IDS = new Set([
  'L1-01', 'L1-02', 'L1-03', 'L1-04', 'L1-06', 'L1-07', 'L1-08', 'L1-11',
  'D01', 'D02', 'D03',
  '001', '003', '006', '011', '013', '021', '027', '031', '033', '036',
  '042', '046', '051', '054', '058', '063', '067', '072', '076', '084',
  '088', '091', '094',
])

const SPEAKING_SET = new Set(Object.values(L3_SPEAKING_POOLS).flat())
const LISTEN_PROCESS_SET = new Set<string>([...L3_LISTENING_POOL, ...L3_PROCESSING_POOL])
const IDLE_SET = new Set<string>(L3_IDLE_POOL)

interface GroupOption {
  id: string
  label: string
  filter: (g: IslandGesture) => boolean
}

const ALL_GESTURES: readonly IslandGesture[] = [...compactGestures, ...dragGestures, ...islandGestures]

const GROUPS: readonly GroupOption[] = [
  { id: 'featured', label: '★ 精选旗舰剧场 (4.2s~6.5s+)', filter: g => FEATURED_IDS.has(g.id) },
  { id: 'l1', label: 'L1 · 屏幕顶端待机 (L1-01~L1-12)', filter: g => g.id.startsWith('L1-') },
  { id: 'l3-drag', label: 'L3 · 被拖动专属 (D01~D03)', filter: g => g.id.startsWith('D') },
  { id: 'l3-listen', label: 'L3 · 录音倾听与思考', filter: g => LISTEN_PROCESS_SET.has(g.id) },
  { id: 'l3-speak', label: 'L3 · TTS 5组情绪说话池', filter: g => SPEAKING_SET.has(g.id) },
  { id: 'l3-idle', label: 'L3 · 悠闲待机 (071~080)', filter: g => IDLE_SET.has(g.id) },
  { id: 'all', label: '全部动作 (115)', filter: () => true },
  { id: 'g01', label: 'L3 · 001–010 问候与登场', filter: g => g.id >= '001' && g.id <= '010' },
  { id: 'g02', label: 'L3 · 011–020 倾听与回应', filter: g => g.id >= '011' && g.id <= '020' },
  { id: 'g03', label: 'L3 · 021–030 思考与推理', filter: g => g.id >= '021' && g.id <= '030' },
  { id: 'g04', label: 'L3 · 031–040 喜悦与庆祝', filter: g => g.id >= '031' && g.id <= '040' },
  { id: 'g05', label: 'L3 · 041–050 关怀与安慰', filter: g => g.id >= '041' && g.id <= '050' },
  { id: 'g06', label: 'L3 · 051–060 道具小剧场', filter: g => g.id >= '051' && g.id <= '060' },
  { id: 'g07', label: 'L3 · 061–070 提醒与状态', filter: g => g.id >= '061' && g.id <= '070' },
  { id: 'g08', label: 'L3 · 071–080 悠闲待机', filter: g => g.id >= '071' && g.id <= '080' },
  { id: 'g09', label: 'L3 · 081–090 音乐与律动', filter: g => g.id >= '081' && g.id <= '090' },
  { id: 'g10', label: 'L3 · 091–100 礼节与告别', filter: g => g.id >= '091' && g.id <= '100' },
]

function formatPhaseLabel(
  phase: SampledPhase,
  loopCycle: number,
  loopTotalCycles: number,
  sustaining: boolean,
  reduced: boolean,
): string {
  if (reduced) return '静态代表帧 (Reduced Motion)'
  switch (phase) {
    case 'intro':
      return '① 起势预备 (Intro)'
    case 'main':
      return '② 主题演出 (Main Act)'
    case 'tailLoop':
      return sustaining
        ? `🔁 ③ 结尾微循环 · 第 ${loopCycle} 拍 (持续驻留中)`
        : `🔁 ③ 结尾微循环 · 第 ${loopCycle} / ${loopTotalCycles} 拍`
    case 'outro':
      return '④ 柔和收势 (Outro)'
    case 'done':
      return '✓ 演出完成 (静息归零)'
  }
}

export function GesturePlayer() {
  const [groupId, setGroupId] = useState('featured')
  const actions = useMemo(() => {
    const group = GROUPS.find(item => item.id === groupId) ?? GROUPS[0]
    return ALL_GESTURES.filter(group.filter)
  }, [groupId])

  const [index, setIndex] = useState(0)
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(true)
  const [restart, setRestart] = useState(0)
  const [speed, setSpeed] = useState(1)
  const [sustain, setSustain] = useState(false)
  const [releaseAtMs, setReleaseAtMs] = useState<number | undefined>(undefined)
  const [autoNext, setAutoNext] = useState(false)
  const [still, setStill] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [dark, setDark] = useState(false)
  const cursor = useRef(0)

  const safeIndex = actions.length > 0 ? index % actions.length : 0
  const action = actions[safeIndex] ?? ALL_GESTURES[0]
  const compact = action.id.startsWith('L1-')
  const timing = getTimelineTiming(action)
  const canSustain = Boolean(action.tailLoop?.sustain)
  const effectiveSustain = sustain && canSustain

  function seek(value: number) {
    cursor.current = value
    setTime(value)
  }

  function choose(nextIndex: number, listLength = actions.length) {
    const wrapped = listLength > 0 ? ((nextIndex % listLength) + listLength) % listLength : 0
    setIndex(wrapped)
    setReleaseAtMs(undefined)
    seek(0)
    setRestart(n => n + 1)
    setPlaying(true)
  }

  function switchGroup(nextGroupId: string) {
    const nextGroup = GROUPS.find(item => item.id === nextGroupId) ?? GROUPS[0]
    const nextList = ALL_GESTURES.filter(nextGroup.filter)
    setGroupId(nextGroupId)
    choose(0, nextList.length)
  }

  function triggerRelease() {
    if (!effectiveSustain || releaseAtMs !== undefined) return
    setReleaseAtMs(cursor.current)
    setPlaying(true)
  }

  const endBoundMs = releaseAtMs !== undefined
    ? releaseAtMs + timing.outroMs
    : effectiveSustain
      ? undefined
      : timing.totalMs

  useEffect(() => {
    document.documentElement.dataset.motion = still ? 'reduced' : 'full'
    if (!playing || still) return
    const begin = performance.now()
    const start = cursor.current
    let frame = 0
    let autoTimer: ReturnType<typeof setTimeout> | undefined

    function advance(now: number) {
      const nextT = start + (now - begin) * speed
      if (endBoundMs !== undefined && nextT >= endBoundMs) {
        seek(endBoundMs)
        setPlaying(false)
        if (autoNext) {
          autoTimer = setTimeout(() => choose(safeIndex + 1), 650)
        }
        return
      }
      seek(nextT)
      frame = requestAnimationFrame(advance)
    }

    frame = requestAnimationFrame(advance)
    return () => {
      cancelAnimationFrame(frame)
      if (autoTimer) clearTimeout(autoTimer)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [safeIndex, action.id, endBoundMs, playing, speed, still, restart, autoNext])

  const sampled = sampleGestureTimeline(action, time, {
    level: compact ? 1 : 3,
    reduced: still,
    sustain: effectiveSustain,
    releaseAtMs,
  })

  const sliderMax = Math.round(
    endBoundMs ?? Math.max(timing.totalMs, Math.ceil((time + 200) / 1000) * 1000),
  )

  return (
    <main className="gesture-player">
      <header className="player-header">
        <h1>灵动岛角色小剧场预览</h1>
        <span className="player-phase-badge" data-phase={sampled.phase}>
          {formatPhaseLabel(
            sampled.phase,
            sampled.loopCycle,
            sampled.loopTotalCycles,
            effectiveSustain && releaseAtMs === undefined,
            still,
          )}
        </span>
      </header>

      <div className="player-controls">
        <label>
          动作组{' '}
          <select value={groupId} onChange={e => switchGroup(e.target.value)}>
            {GROUPS.map(g => (
              <option key={g.id} value={g.id}>
                {g.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          动作{' '}
          <select value={safeIndex} onChange={e => choose(Number(e.target.value))}>
            {actions.map((item, i) => {
              const sec = (getTimelineTiming(item).totalMs / 1000).toFixed(1)
              const star = FEATURED_IDS.has(item.id) ? '★ ' : ''
              return (
                <option key={item.id} value={i}>
                  {star}{item.id} · {item.name} ({sec}s)
                </option>
              )
            })}
          </select>
        </label>
        <button type="button" onClick={() => choose(safeIndex - 1)}>上一个</button>
        <button type="button" onClick={() => choose(safeIndex + 1)}>下一个</button>
      </div>

      <section className="player-stage" data-dark={dark} data-compact={compact}>
        <div className="island-gesture-preview__stage" data-compact={compact}>
          <div className={'island-gesture-preview__body dynamic-island dynamic-island--' + (compact ? 'compact' : 'voice')}>
            <IslandEyes playing={false} expression={sampled.eyes} />
          </div>
          <IslandGestureLayer
            key={`${action.id}:${restart}`}
            action={action}
            level={compact ? 1 : 3}
            reduced={still}
            time={time}
            sustain={effectiveSustain}
            releaseAtMs={releaseAtMs}
          />
        </div>
      </section>

      <label className="player-timeline">
        播放进度
        <input
          type="range"
          min="0"
          max={sliderMax}
          step="1"
          value={Math.min(sliderMax, Math.round(time))}
          onChange={e => {
            setPlaying(false)
            seek(Number(e.target.value))
          }}
        />
        <output>
          {(time / 1000).toFixed(2)} / {(timing.totalMs / 1000).toFixed(2)} 秒
          {timing.hasLoop ? ` · 尾循环 ${timing.cycles}×${timing.cycleMs}ms` : ''}
        </output>
      </label>

      <div className="player-controls">
        <button
          type="button"
          disabled={still}
          onClick={() => {
            if (endBoundMs !== undefined && time >= endBoundMs) {
              setReleaseAtMs(undefined)
              seek(0)
            }
            setPlaying(!playing)
          }}
        >
          {playing && !still ? '暂停' : '播放'}
        </button>
        <button type="button" onClick={() => choose(safeIndex)}>重播</button>
        <button
          type="button"
          disabled={still}
          onClick={() => {
            setPlaying(false)
            const cap = endBoundMs ?? time + 2000
            seek(Math.min(cap, time + 1000 / 60))
          }}
        >
          下一帧
        </button>
        {canSustain && (
          <>
            <label>
              <input
                type="checkbox"
                checked={sustain}
                onChange={e => {
                  const next = e.target.checked
                  setSustain(next)
                  setReleaseAtMs(undefined)
                  if (next && !playing) setPlaying(true)
                }}
              />{' '}
              持续驻留尾循环 (Sustain)
            </label>
            <button
              type="button"
              disabled={!effectiveSustain || releaseAtMs !== undefined || still}
              onClick={triggerRelease}
            >
              优雅收势 (Release)
            </button>
          </>
        )}
        <label>
          速度{' '}
          <select value={speed} onChange={e => setSpeed(Number(e.target.value))}>
            {[0.25, 0.5, 1, 1.5].map(n => (
              <option key={n} value={n}>
                {n}×
              </option>
            ))}
          </select>
        </label>
        <label>
          <input type="checkbox" checked={autoNext} onChange={e => setAutoNext(e.target.checked)} /> 自动连播
        </label>
        <label>
          <input type="checkbox" checked={still} onChange={e => setStill(e.target.checked)} /> 静态姿势
        </label>
        <label>
          <input type="checkbox" checked={dark} onChange={e => setDark(e.target.checked)} /> 深色背景
        </label>
      </div>
    </main>
  )
}

const rootElement = document.getElementById('root')
if (rootElement) {
  createRoot(rootElement).render(<GesturePlayer />)
}
