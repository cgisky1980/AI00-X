import { useState } from 'react'
import { Button, Select, Switch } from '@/component-library'
import { IslandEyes } from './activities/IslandEyes'
import { IslandGestureLayer } from './IslandGestureLayer'
import { compactGestures, gestureById, islandGestures } from '../store/islandGestures'
import { getTimelineTotalDuration } from '../store/islandGestureTimeline'
import { useReducedGestureMotion } from '../hooks/useIslandGesture'
import './IslandLimbs.scss'

export function IslandGesturePreview() {
  const [selected, select] = useState('L1-01')
  const [playCount, setPlayCount] = useState(0)
  const [paused, setPaused] = useState(false)
  const [sustain, setSustain] = useState(false)
  const [releasing, setReleasing] = useState(false)
  const [staticPreview, setStaticPreview] = useState(false)
  const reduced = useReducedGestureMotion() || staticPreview
  const action = gestureById.get(selected)
  const compact = selected.startsWith('L1-')
  const canSustain = Boolean(action?.tailLoop?.sustain)
  const options = (compact ? compactGestures : islandGestures).map(item => ({
    value: item.id,
    label: `${item.id} · ${item.name} (${(getTimelineTotalDuration(item) / 1000).toFixed(1)}s)`,
  }))

  function resetPlay(nextId?: string) {
    if (nextId !== undefined) select(nextId)
    setPaused(false)
    setReleasing(false)
    setPlayCount(count => count + 1)
  }

  return (
    <>
      <Button onClick={() => resetPlay(compact ? '001' : 'L1-01')}>
        {compact ? 'L1 待机 · 切换到 L3' : 'L3 对话 · 切换到 L1'}
      </Button>
      <div className="island-gesture-preview">
        <div className="island-gesture-preview__stage" data-compact={compact}>
          <div className={'island-gesture-preview__body dynamic-island dynamic-island--' + (compact ? 'compact' : 'voice')}>
            <IslandEyes playing={false} expression={action?.eyes} />
          </div>
          {action && (
            <IslandGestureLayer
              key={selected + ':' + playCount}
              action={action}
              level={compact ? 1 : 3}
              reduced={reduced}
              paused={paused}
              sustain={sustain && canSustain}
              releasing={releasing}
            />
          )}
        </div>
      </div>
      <Select
        options={options}
        value={selected}
        onChange={value => resetPlay(String(value))}
        aria-label="选择动作"
      />
      <Button onClick={() => resetPlay()}>重播</Button>
      <Button disabled={reduced} onClick={() => setPaused(value => !value)}>
        {paused ? '继续' : '暂停'}
      </Button>
      {canSustain && (
        <>
          <label>
            <Switch
              checked={sustain}
              onChange={event => {
                setSustain(event.currentTarget.checked)
                setReleasing(false)
              }}
            />{' '}
            驻留循环
          </label>
          <Button
            disabled={!sustain || releasing || reduced}
            onClick={() => setReleasing(true)}
          >
            柔和收势
          </Button>
        </>
      )}
      <label>
        <Switch checked={staticPreview} onChange={event => setStaticPreview(event.currentTarget.checked)} /> 静态姿态
      </label>
    </>
  )
}
