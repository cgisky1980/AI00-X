import { useState } from 'react'
import { Button, Select, Switch } from '@/component-library'
import { IslandEyes } from './activities/IslandEyes'
import { IslandGestureLayer } from './IslandGestureLayer'
import { compactGestures, gestureById, islandGestures } from '../store/islandGestures'
import { useReducedGestureMotion } from '../hooks/useIslandGesture'
import './IslandLimbs.scss'



export function IslandGesturePreview() {
  const [selected, select] = useState('L1-01')
  const [playCount, setPlayCount] = useState(0)
  const [paused, setPaused] = useState(false)
  const [staticPreview, setStaticPreview] = useState(false)
  const reduced = useReducedGestureMotion() || staticPreview
  const action = gestureById.get(selected)
  const compact = selected.startsWith('L1-')
  const options = (compact ? compactGestures : islandGestures).map(({ id, name }) => ({ value: id, label: id + ' · ' + name }))
  return <>
    <Button onClick={() => { select(compact ? '001' : 'L1-01'); setPaused(false) }}>{compact ? 'L1 待机 · 切换到 L3' : 'L3 对话 · 切换到 L1'}</Button>
    <div className="island-gesture-preview">
      <div className="island-gesture-preview__stage" data-compact={compact}>
        <div className={'island-gesture-preview__body dynamic-island dynamic-island--' + (compact ? 'compact' : 'voice')}><IslandEyes playing={false} expression={action?.eyes} /></div>
        {action && <IslandGestureLayer key={selected + ':' + playCount} action={action} level={compact ? 1 : 3} reduced={reduced} paused={paused} />}
      </div>
    </div>
    <Select options={options} value={selected} onChange={value => { select(String(value)); setPaused(false) }} aria-label="选择动作" />
    <Button onClick={() => { setPaused(false); setPlayCount(count => count + 1) }}>重播</Button>
    <Button disabled={reduced} onClick={() => setPaused(value => !value)}>{paused ? '继续' : '暂停'}</Button>
    <label><Switch checked={staticPreview} onChange={event => setStaticPreview(event.currentTarget.checked)} /> 静态姿态</label>
  </>
}
