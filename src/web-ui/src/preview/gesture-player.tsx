import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { IslandGestureLayer } from '../tools/island/components/IslandGestureLayer'
import { IslandEyes } from '../tools/island/components/activities/IslandEyes'
import { compactGestures, islandGestures } from '../tools/island/store/islandGestures'
import '../tools/island/components/DynamicIsland.scss'
import '../tools/island/components/IslandLimbs.scss'
import './gesture-player.scss'


function Player() {
  const [level, setLevel] = useState<1 | 3>(1)
  const actions = level === 1 ? compactGestures : islandGestures
  const [index, setIndex] = useState(0)
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(true)
  const [restart, setRestart] = useState(0)
  const [speed, setSpeed] = useState(1)
  const [still, setStill] = useState(matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [dark, setDark] = useState(false)
  const cursor = useRef(0)
  const action = actions[index]
  const compact = action.id.startsWith('L1-')
  function seek(value: number) { cursor.current = value; setTime(value) }
  function choose(next: number) {
    setIndex((next + actions.length) % actions.length)
    seek(0)
    setRestart(n => n + 1)
    setPlaying(true)
  }
  useEffect(() => {
    document.documentElement.dataset.motion = still ? 'reduced' : 'full'
    if (!playing || still) return
    const begin = performance.now()
    const start = cursor.current
    let frame = 0
    function advance(now: number) {
      const t = Math.min(action.duration, start + (now - begin) * speed)
      seek(t)
      if (t < action.duration) frame = requestAnimationFrame(advance)
      else setPlaying(false)
    }
    frame = requestAnimationFrame(advance)
    return () => cancelAnimationFrame(frame)
  }, [index, action.duration, playing, speed, still, restart])
  return <main className="gesture-player">
    <h1>灵动岛动作预览</h1>
    <div className="player-controls">
      <label>动作组 <select value={level} onChange={e => { setLevel(Number(e.target.value) === 1 ? 1 : 3); choose(0) }}>
        <option value={1}>L1 · 待机</option><option value={3}>L3 · 对话</option>
      </select></label>
      <label>动作 <select value={index} onChange={e => choose(Number(e.target.value))}>
        {actions.map((item, i) => <option key={item.id} value={i}>{item.id} · {item.name}</option>)}
      </select></label>
      <button onClick={() => choose(index - 1)}>上一个</button><button onClick={() => choose(index + 1)}>下一个</button>
    </div>
    <section className="player-stage" data-dark={dark}>
      <div className="island-gesture-preview__stage" data-compact={compact}>
        <div className={'island-gesture-preview__body dynamic-island dynamic-island--' + (compact ? 'compact' : 'voice')}><IslandEyes playing={false} expression={action.eyes} /></div>
        <IslandGestureLayer key={action.id} action={action} level={compact ? 1 : 3} reduced={still} time={time} />
      </div>
    </section>
    <label className="player-timeline">播放进度
      <input type="range" min="0" max={action.duration} step="1" value={Math.round(time)}
        onChange={e => { setPlaying(false); seek(Number(e.target.value)) }} />
      <output>{(time / 1000).toFixed(2)} / {(action.duration / 1000).toFixed(2)} 秒</output>
    </label>
    <div className="player-controls">
      <button disabled={still} onClick={() => { if (time >= action.duration) seek(0); setPlaying(!playing) }}>{playing && !still ? '暂停' : '播放'}</button>
      <button onClick={() => choose(index)}>重播</button>
      <button disabled={still} onClick={() => { setPlaying(false); seek(Math.min(action.duration, time + 1000 / 60)) }}>下一帧</button>
      <label>速度 <select value={speed} onChange={e => setSpeed(Number(e.target.value))}>{[.25,.5,1,1.5].map(n => <option key={n} value={n}>{n}×</option>)}</select></label>
      <label><input type="checkbox" checked={still} onChange={e => setStill(e.target.checked)} /> 静态姿势</label>
      <label><input type="checkbox" checked={dark} onChange={e => setDark(e.target.checked)} /> 深色背景</label>
    </div>
  </main>
}
createRoot(document.getElementById('root')!).render(<Player />)
