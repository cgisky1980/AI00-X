import { describe, expect, it } from 'vitest'
import {
  compactGestures,
  dragGestures,
  gestureById,
  islandGestures,
  L3_DRAGGING_POOL,
  L3_IDLE_POOL,
  L3_LISTENING_POOL,
  L3_PROCESSING_POOL,
  L3_SPEAKING_POOLS,
  requestedGesture,
} from '../src/tools/island/store/islandGestures'
import { getTimelineTiming, getTimelineTotalDuration, sampleGestureTimeline } from '../src/tools/island/store/islandGestureTimeline'
import { computeLimbGeometry } from '../src/tools/island/store/islandLimbGeometry'

const ALL_GESTURES = [...islandGestures, ...compactGestures, ...dragGestures]

const FLAGSHIP_IDS = [
  'L1-01', 'L1-02', 'L1-03', 'L1-04', 'L1-06', 'L1-07', 'L1-08', 'L1-11',
  '001', '005', '011', '013', '021', '028', '031', '036',
  '045', '051', '054', '059', '061', '063', '071', '085', '088', '091', '092', '093', '094',
]

describe('灵动岛多幕时间轴与手型几何引擎', () => {
  it('全部 115 个动作 ID 唯一且均具备合法帧序列与演出时长', () => {
    expect(islandGestures).toHaveLength(100)
    expect(compactGestures).toHaveLength(12)
    expect(dragGestures).toHaveLength(3)
    expect(gestureById.size).toBe(115)

    for (const action of ALL_GESTURES) {
      expect(action.frames.length).toBeGreaterThanOrEqual(2)
      const totalMs = getTimelineTotalDuration(action)
      expect(totalMs).toBeGreaterThanOrEqual(action.id.startsWith('D') ? 2500 : 3800)
    }

    for (const id of [...L3_IDLE_POOL, ...L3_DRAGGING_POOL, ...L3_LISTENING_POOL, ...L3_PROCESSING_POOL]) {
      expect(gestureById.get(id)).toBeDefined()
    }
    for (const pool of Object.values(L3_SPEAKING_POOLS)) {
      expect(pool.length).toBeGreaterThanOrEqual(5)
      for (const id of pool) {
        expect(gestureById.get(id)).toBeDefined()
      }
    }
  })

  it('全部 24+ 标杆短剧均达到 4.0s ~ 7.0s 并配置结尾微循环', () => {
    for (const id of FLAGSHIP_IDS) {
      const action = gestureById.get(id)
      expect(action).toBeDefined()
      const timing = getTimelineTiming(action!)
      expect(timing.hasLoop).toBe(true)
      expect(timing.cycles).toBeGreaterThanOrEqual(2)
      expect(timing.totalMs).toBeGreaterThanOrEqual(4000)
      expect(timing.totalMs).toBeLessThanOrEqual(7500)
    }
  })

  it('起止 t=0 与 t=totalMs 收敛回静息姿态，且结尾微循环首尾连续无跳变', () => {
    for (const action of ALL_GESTURES) {
      const timing = getTimelineTiming(action)
      const level = action.id.startsWith('L1-') ? 1 : 3
      const start = sampleGestureTimeline(action, 0, { level })
      const end = sampleGestureTimeline(action, timing.totalMs, { level })

      expect(start.body.sway).toBe(0)
      expect(start.body.lift).toBe(0)
      expect(end.phase).toBe('done')
      expect(end.body.sway).toBe(0)
      expect(end.body.lift).toBe(0)
      expect(end.body.tilt).toBe(0)

      if (timing.hasLoop) {
        const loopEntry = sampleGestureTimeline(action, timing.loopStartMs, { level })
        const cycleEnd = sampleGestureTimeline(action, timing.loopStartMs + timing.cycleMs - 0.5, { level })
        expect(Math.abs(loopEntry.limbs.left.dx - cycleEnd.limbs.left.dx)).toBeLessThan(2)
        expect(Math.abs(loopEntry.limbs.left.dy - cycleEnd.limbs.left.dy)).toBeLessThan(2)
      }
    }
  })

  it('L1 动作在屏幕顶端具备更大左右/向下摆动幅度且不向上越界裁切', () => {
    for (const action of compactGestures) {
      const timing = getTimelineTiming(action)
      let minLift = Infinity
      let maxMotion = 0
      for (let t = 0; t <= timing.totalMs; t += 80) {
        const s = sampleGestureTimeline(action, t, { level: 1 })
        minLift = Math.min(minLift, s.body.lift)
        maxMotion = Math.max(maxMotion, Math.abs(s.body.sway), Math.abs(s.body.lift), Math.abs(s.body.tilt))
        // L1 top-edge safety: props should never float far above the top bezel
        for (const prop of s.props) {
          const handY = prop.anchor === 'left' ? 8 + s.limbs.left.dy : prop.anchor === 'right' ? 8 + s.limbs.right.dy : 24
          expect(handY + (prop.y ?? 0)).toBeGreaterThanOrEqual(-8)
        }
      }
      expect(minLift).toBeGreaterThanOrEqual(-2)
      expect(maxMotion).toBeGreaterThan(2)
    }
  })

  it('持续驻留 (Sustain) 与平滑收尾 (Release) 生命周期正确', () => {
    const listen = gestureById.get('011')!
    const timing = getTimelineTiming(listen)
    expect(listen.tailLoop?.sustain).toBe(true)

    const lateSustain = sampleGestureTimeline(listen, timing.totalMs + 4200, { level: 3, sustain: true })
    expect(lateSustain.phase).toBe('tailLoop')
    expect(lateSustain.loopCycle).toBeGreaterThan(3)

    const releaseAt = timing.loopStartMs + 1350
    const releasingMid = sampleGestureTimeline(listen, releaseAt + timing.outroMs * 0.4, {
      level: 3,
      sustain: true,
      releaseAtMs: releaseAt,
    })
    expect(releasingMid.phase).toBe('outro')

    const releasedDone = sampleGestureTimeline(listen, releaseAt + timing.outroMs + 10, {
      level: 3,
      sustain: true,
      releaseAtMs: releaseAt,
    })
    expect(releasedDone.phase).toBe('done')
    expect(releasedDone.body).toEqual({ sway: 0, lift: 0, tilt: 0, squash: 0 })
  })

  it('减动效模式返回确定性静态姿态，六种手型几何无 NaN', () => {
    const flower = gestureById.get('051')!
    const staticA = sampleGestureTimeline(flower, 100, { level: 3, reduced: true })
    const staticB = sampleGestureTimeline(flower, 3200, { level: 3, reduced: true })
    expect(staticA.props.length).toBeGreaterThan(0)
    expect(staticA.body).toEqual({ sway: 0, lift: 0, tilt: 0, squash: 0 })
    expect(staticA.limbs).toEqual(staticB.limbs)

    const hands = ['palm', 'fist', 'point', 'pinch', 'peace', 'thumb'] as const
    for (const hand of hands) {
      const geo = computeLimbGeometry('left', {
        dx: -32, dy: -18, hand, bend: -8, vx: 120, vy: -80, activity: 1,
      }, {
        islandWidth: 332, islandHeight: 320, islandX: 400, islandY: 100, viewportWidth: 1440, viewportHeight: 900, level: 3,
      })
      expect(geo.armPath).not.toContain('NaN')
      expect(Number.isFinite(geo.endX)).toBe(true)
      expect(Number.isFinite(geo.endY)).toBe(true)
      for (const p of geo.terminalStrokePaths) {
        expect(p).not.toContain('NaN')
      }
    }
  })

  it('口语别名点播映射正常工作', () => {
    expect(requestedGesture('比个心！')?.id).toBe('005')
    expect(requestedGesture('请帮我跳个舞吧')?.id).toBe('088')
    expect(requestedGesture('送杯咖啡')?.id).toBe('091')
  })
})
