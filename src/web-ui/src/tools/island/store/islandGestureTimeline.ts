import type { EyeExpression } from '../components/activities/IslandEyes'
import type { Hand, IslandGesture, Limb, Pose, Prop, Reach } from './islandGestures'

export type EaseKind = 'smooth' | 'snap' | 'overshoot' | 'spring' | 'bounce' | 'sine' | 'linear'

export interface BodyPose {
  /** 水平重心微移 (px, L3 建议 ±6，L1 可达 ±12) */
  sway?: number
  /** 垂直起伏/轻跳 (px, 向上为负；L1 贴顶限制 >= -2，向下可达 +12) */
  lift?: number
  /** 角色微倾角 (deg, L3 建议 ±4°，L1 可达 ±7°) */
  tilt?: number
  /** 挤压拉伸系数 (-0.08 压扁 ~ +0.08 拉伸) */
  squash?: number
}

export type PropFxKind = 'pulse' | 'float' | 'sparkle' | 'steam' | 'spin' | 'notes' | 'confetti'

export interface PropSprite {
  kind: Prop
  anchor?: 'left' | 'right' | 'body' | 'free'
  x?: number
  /** 相对锚点偏移 (px，向上为负) */
  y?: number
  scale?: number
  rotate?: number
  opacity?: number
  fx?: PropFxKind
}

export interface TailLoopSpec {
  /** 循环段起始帧索引（基于 action.frames，闭区间） */
  startIndex: number
  /** 循环段结束帧索引（基于 action.frames，闭区间） */
  endIndex: number
  /** 单次播放默认循环拍数（如 2 ~ 3 圈） */
  cycles: number
  /** 单圈循环时长 (ms)，建议 760 ~ 1150ms */
  cycleMs: number
  /** 是否允许在 listening / processing / speaking / attention 下驻留循环 */
  sustain?: boolean
}

export interface TimelinePose extends Pose {
  weight?: number
  ease?: EaseKind
  body?: BodyPose
  eyes?: EyeExpression
  props?: readonly PropSprite[]
}

export interface TimelineGesture extends IslandGesture {
  frames: readonly TimelinePose[]
  tailLoop?: TailLoopSpec
  outroMs?: number
}

export interface SampledLimbState {
  dx: number
  dy: number
  hand: Hand
  bend: number
  vx: number
  vy: number
  /** 0 = 完全静息，1 = 完全伸展激活 */
  activity: number
}

export type SampledPhase = 'intro' | 'main' | 'tailLoop' | 'outro' | 'done'

export interface SampledFrame {
  phase: SampledPhase
  loopCycle: number
  loopTotalCycles: number
  loopProgress: number
  progress: number
  limbs: Record<Limb, SampledLimbState>
  body: Required<BodyPose>
  props: PropSprite[]
  eyes: EyeExpression
  gazeProp?: PropSprite
  leadLimb?: Limb
}

export interface SampleOptions {
  level?: number
  reduced?: boolean
  sustain?: boolean
  releaseAtMs?: number
}

export interface TimelineTiming {
  introMainMs: number
  loopStartMs: number
  loopTotalMs: number
  cycleMs: number
  cycles: number
  outroMs: number
  totalMs: number
  hasLoop: boolean
}

const ALL_LIMBS: readonly Limb[] = ['left', 'right', 'leftFoot', 'rightFoot']
const ZERO_BODY: Required<BodyPose> = { sway: 0, lift: 0, tilt: 0, squash: 0 }
const REST_POSE: TimelinePose = { limbs: [], body: ZERO_BODY }
const EYE_ANTICIPATION_MS = 120

const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(max, n))
const mix = (a: number, b: number, t: number) => a + (b - a) * t

export function applyEase(rawT: number, kind: EaseKind = 'smooth'): number {
  const t = clamp(rawT, 0, 1)
  switch (kind) {
    case 'linear':
      return t
    case 'smooth':
      return t * t * (3 - 2 * t)
    case 'snap':
      return 1 - (1 - t) ** 3
    case 'sine':
      return 0.5 - 0.5 * Math.cos(Math.PI * t)
    case 'overshoot': {
      const c1 = 1.95
      const c3 = c1 + 1
      const u = t - 1
      return 1 + c3 * u * u * u + c1 * u * u
    }
    case 'spring': {
      if (t === 0 || t === 1) return t
      return 1 - Math.exp(-6.2 * t) * Math.cos(9.5 * t)
    }
    case 'bounce': {
      const n1 = 7.5625
      const d1 = 2.75
      let u = t
      if (u < 1 / d1) return n1 * u * u
      if (u < 2 / d1) {
        u -= 1.5 / d1
        return n1 * u * u + 0.75
      }
      if (u < 2.5 / d1) {
        u -= 2.25 / d1
        return n1 * u * u + 0.9375
      }
      u -= 2.625 / d1
      return n1 * u * u + 0.984375
    }
  }
}

export function defaultLimbOffset(limb: Limb, level: number): { dx: number; dy: number; hand: Hand; bend: number } {
  const left = limb === 'left' || limb === 'leftFoot'
  const foot = limb.endsWith('Foot')
  const direction = left ? 1 : -1
  const restX = level === 1 ? 4 : foot ? 2 : 6
  const restY = level === 1 ? (foot ? 5 : 2) : foot ? 10 : 8
  return {
    dx: -direction * restX,
    dy: restY,
    hand: 'palm',
    bend: 0,
  }
}

function normalizePoseProps(pose: TimelinePose): PropSprite[] {
  if (pose.props && pose.props.length > 0) {
    return pose.props.map(item => ({
      kind: item.kind,
      anchor: item.anchor ?? 'left',
      x: item.x ?? 0,
      y: item.y ?? 0,
      scale: item.scale ?? 1,
      rotate: item.rotate ?? 0,
      opacity: item.opacity ?? 1,
      fx: item.fx,
    }))
  }
  if (pose.prop) {
    return [{
      kind: pose.prop,
      anchor: pose.hand ?? 'left',
      x: 0,
      y: -(pose.lift ?? 0),
      scale: 1,
      rotate: 0,
      opacity: 1,
    }]
  }
  return []
}

function normalizeBody(pose: TimelinePose, level = 3): Required<BodyPose> {
  const isL1 = level === 1
  return {
    sway: clamp(pose.body?.sway ?? 0, isL1 ? -12 : -6, isL1 ? 12 : 6),
    lift: clamp(pose.body?.lift ?? 0, isL1 ? -2 : -8, isL1 ? 12 : 5),
    tilt: clamp(pose.body?.tilt ?? 0, isL1 ? -7 : -4, isL1 ? 7 : 4),
    squash: clamp(pose.body?.squash ?? 0, isL1 ? -0.08 : -0.06, isL1 ? 0.08 : 0.06),
  }
}

function resolveLimbInPose(pose: TimelinePose, limb: Limb, level: number): {
  dx: number
  dy: number
  hand: Hand
  bend: number
  active: number
} {
  const base = defaultLimbOffset(limb, level)
  const reach = pose.limbs.find(item => item[0] === limb)
  if (!reach) {
    return { ...base, active: 0 }
  }
  return {
    dx: reach[1],
    dy: reach[2],
    hand: reach[3] ?? 'palm',
    bend: reach[4] ?? 0,
    active: 1,
  }
}

function createBreathingCompanion(pose: TimelinePose, level: number): TimelinePose {
  const nudgedLimbs: Reach[] = pose.limbs.map(reach => {
    const [limb, dx, dy, hand, bend] = reach
    const foot = limb.endsWith('Foot')
    const deltaY = foot ? 2.5 : -3.5
    const deltaX = limb === 'left' ? -2 : limb === 'right' ? 2 : 0
    return [limb, dx + deltaX, dy + deltaY, hand ?? 'palm', (bend ?? 0) * 0.85] as const
  })
  if (nudgedLimbs.length === 0) {
    const defL = defaultLimbOffset('leftFoot', level)
    nudgedLimbs.push(['leftFoot', defL.dx - 2, defL.dy + 4, 'palm', 0])
  }
  const baseBody = normalizeBody(pose, level)
  const baseProps = normalizePoseProps(pose)
  const isL1 = level === 1
  return {
    limbs: nudgedLimbs,
    ease: 'sine',
    weight: 1,
    eyes: pose.eyes,
    body: {
      sway: clamp(baseBody.sway * 0.75 + (baseBody.sway >= 0 ? 1.5 : -1.5), isL1 ? -12 : -6, isL1 ? 12 : 6),
      lift: clamp(baseBody.lift + (isL1 ? 1.8 : -1.8), isL1 ? -2 : -8, isL1 ? 12 : 5),
      tilt: clamp(baseBody.tilt + (baseBody.tilt >= 0 ? 1.1 : -1.1), isL1 ? -7 : -4, isL1 ? 7 : 4),
      squash: clamp(baseBody.squash + 0.02, isL1 ? -0.08 : -0.06, isL1 ? 0.08 : 0.06),
    },
    props: baseProps.map(sprite => ({
      ...sprite,
      y: (sprite.y ?? 0) - 3,
      scale: (sprite.scale ?? 1) * 1.06,
      rotate: (sprite.rotate ?? 0) + 4,
    })),
  }
}

export function getTimelineTiming(action: IslandGesture): TimelineTiming {
  const tg = action as TimelineGesture
  const frames = tg.frames
  const loop = tg.tailLoop
  if (!loop || frames.length === 0 || loop.cycles <= 0 || loop.cycleMs <= 0) {
    const totalMs = Math.max(400, action.duration)
    const outroMs = Math.min(Math.round(totalMs * 0.24), 680)
    return {
      introMainMs: totalMs - outroMs,
      loopStartMs: totalMs - outroMs,
      loopTotalMs: 0,
      cycleMs: 0,
      cycles: 0,
      outroMs,
      totalMs,
      hasLoop: false,
    }
  }
  const startIndex = clamp(loop.startIndex, 0, frames.length - 1)
  const endIndex = clamp(Math.max(startIndex, loop.endIndex), startIndex, frames.length - 1)
  const postFrames = Math.max(0, frames.length - 1 - endIndex)
  const outroMs = tg.outroMs ?? (580 + postFrames * 340)
  const loopTotalMs = loop.cycles * loop.cycleMs
  const minIntroMainMs = Math.max(680, (startIndex + 1) * 320)
  const introMainMs = Math.max(minIntroMainMs, action.duration - loopTotalMs - outroMs)
  const totalMs = introMainMs + loopTotalMs + outroMs
  return {
    introMainMs,
    loopStartMs: introMainMs,
    loopTotalMs,
    cycleMs: loop.cycleMs,
    cycles: loop.cycles,
    outroMs,
    totalMs,
    hasLoop: true,
  }
}

export function getTimelineTotalDuration(action: IslandGesture): number {
  return getTimelineTiming(action).totalMs
}

export function findRepresentativePoseIndex(action: IslandGesture): number {
  const tg = action as TimelineGesture
  const frames = tg.frames
  if (frames.length === 0) return 0
  let bestIndex = tg.tailLoop ? clamp(tg.tailLoop.startIndex, 0, frames.length - 1) : Math.floor(frames.length / 2)
  let bestScore = -Infinity
  frames.forEach((frame, index) => {
    const sprites = normalizePoseProps(frame)
    if (sprites.length > 0) {
      const topLift = Math.max(...sprites.map(s => -(s.y ?? 0) + (s.scale ?? 1) * 12))
      if (topLift > bestScore) {
        bestScore = topLift
        bestIndex = index
      }
    }
  })
  return bestIndex
}

function interpolatePropLists(before: TimelinePose, after: TimelinePose, rawFraction: number, eased: number): PropSprite[] {
  const listA = normalizePoseProps(before)
  const listB = normalizePoseProps(after)
  if (listA.length === 0 && listB.length === 0) return []

  const result: PropSprite[] = []
  const usedB = new Set<number>()

  for (const a of listA) {
    const matchIdx = listB.findIndex((b, idx) => !usedB.has(idx) && b.kind === a.kind && (b.anchor ?? 'left') === (a.anchor ?? 'left'))
    if (matchIdx >= 0) {
      usedB.add(matchIdx)
      const b = listB[matchIdx]
      result.push({
        kind: a.kind,
        anchor: rawFraction < 0.5 ? a.anchor : b.anchor,
        x: mix(a.x ?? 0, b.x ?? 0, eased),
        y: mix(a.y ?? 0, b.y ?? 0, eased),
        scale: Math.max(0.05, mix(a.scale ?? 1, b.scale ?? 1, eased)),
        rotate: mix(a.rotate ?? 0, b.rotate ?? 0, eased),
        opacity: clamp(mix(a.opacity ?? 1, b.opacity ?? 1, clamp(rawFraction, 0, 1)), 0, 1),
        fx: rawFraction < 0.5 ? (a.fx ?? b.fx) : (b.fx ?? a.fx),
      })
    } else if (listB.length === 1 && listA.length === 1 && !usedB.has(0) && a.kind === listB[0].kind) {
      // Cross-hand toss (e.g. star tossed from left hand to right hand)
      usedB.add(0)
      const b = listB[0]
      result.push({
        kind: a.kind,
        anchor: rawFraction < 0.5 ? a.anchor : b.anchor,
        x: mix(a.x ?? 0, b.x ?? 0, eased),
        y: mix(a.y ?? 0, b.y ?? 0, eased),
        scale: Math.max(0.05, mix(a.scale ?? 1, b.scale ?? 1, eased)),
        rotate: mix(a.rotate ?? 0, b.rotate ?? 0, eased),
        opacity: clamp(mix(a.opacity ?? 1, b.opacity ?? 1, clamp(rawFraction, 0, 1)), 0, 1),
        fx: rawFraction < 0.5 ? (a.fx ?? b.fx) : (b.fx ?? a.fx),
      })
    } else {
      const fadeOut = clamp(1 - rawFraction * 1.15, 0, 1)
      if (fadeOut > 0.01) {
        result.push({
          ...a,
          scale: Math.max(0.1, (a.scale ?? 1) * (0.72 + 0.28 * fadeOut)),
          opacity: (a.opacity ?? 1) * fadeOut,
        })
      }
    }
  }

  listB.forEach((b, idx) => {
    if (usedB.has(idx)) return
    const popIn = clamp(eased, 0, 1)
    const fadeIn = clamp(rawFraction * 1.25, 0, 1)
    if (fadeIn > 0.01) {
      result.push({
        ...b,
        scale: Math.max(0.1, (b.scale ?? 1) * (0.55 + 0.45 * popIn)),
        opacity: (b.opacity ?? 1) * fadeIn,
      })
    }
  })

  return result
}

function interpolatePosePair(
  before: TimelinePose,
  after: TimelinePose,
  rawFraction: number,
  easeKind: EaseKind,
  level: number,
  segmentDurationSec: number,
  phase: SampledPhase,
  loopCycle: number,
  loopTotalCycles: number,
  loopProgress: number,
  overallProgress: number,
  defaultEyes: EyeExpression,
): SampledFrame {
  const t = clamp(rawFraction, 0, 1)
  const eased = applyEase(t, easeKind)
  const dt = 0.02
  const tPrev = clamp(t - dt, 0, 1)
  const tNext = clamp(t + dt, 0, 1)
  const denom = Math.max(0.001, (tNext - tPrev) * Math.max(0.08, segmentDurationSec))
  const dEaseDt = (applyEase(tNext, easeKind) - applyEase(tPrev, easeKind)) / denom

  const limbs = {} as Record<Limb, SampledLimbState>
  for (const limb of ALL_LIMBS) {
    const a = resolveLimbInPose(before, limb, level)
    const b = resolveLimbInPose(after, limb, level)
    limbs[limb] = {
      dx: mix(a.dx, b.dx, eased),
      dy: mix(a.dy, b.dy, eased),
      hand: t < 0.45 ? a.hand : b.hand,
      bend: mix(a.bend, b.bend, eased),
      vx: (b.dx - a.dx) * dEaseDt,
      vy: (b.dy - a.dy) * dEaseDt,
      activity: clamp(mix(a.active, b.active, clamp(t, 0, 1)), 0, 1),
    }
  }

  const bodyA = normalizeBody(before, level)
  const bodyB = normalizeBody(after, level)
  const isL1 = level === 1
  const body: Required<BodyPose> = {
    sway: clamp(mix(bodyA.sway, bodyB.sway, eased), isL1 ? -12 : -6, isL1 ? 12 : 6),
    lift: clamp(mix(bodyA.lift, bodyB.lift, eased), isL1 ? -2 : -8, isL1 ? 12 : 5),
    tilt: clamp(mix(bodyA.tilt, bodyB.tilt, eased), isL1 ? -7 : -4, isL1 ? 7 : 4),
    squash: clamp(mix(bodyA.squash, bodyB.squash, eased), isL1 ? -0.08 : -0.06, isL1 ? 0.08 : 0.06),
  }

  const props = interpolatePropLists(before, after, t, eased)
  const activePose = t < 0.5 ? before : after
  const eyes = activePose.eyes ?? defaultEyes
  const leadLimb = activePose.limbs[0]?.[0] ?? before.limbs[0]?.[0] ?? after.limbs[0]?.[0]

  return {
    phase,
    loopCycle,
    loopTotalCycles,
    loopProgress,
    progress: overallProgress,
    limbs,
    body,
    props,
    eyes,
    gazeProp: props[0],
    leadLimb,
  }
}

function sampleWeightedChain(
  poses: readonly TimelinePose[],
  localMs: number,
  durationMs: number,
  level: number,
  phaseResolver: (segIndex: number, totalSegs: number) => SampledPhase,
  loopCycle: number,
  loopTotalCycles: number,
  loopProgress: number,
  overallProgress: number,
  defaultEyes: EyeExpression,
): SampledFrame {
  if (poses.length === 0) {
    return interpolatePosePair(REST_POSE, REST_POSE, 1, 'smooth', level, 0.2, 'done', 0, loopTotalCycles, 0, 1, defaultEyes)
  }
  if (poses.length === 1 || durationMs <= 0) {
    return interpolatePosePair(poses[0], poses[0], 1, 'smooth', level, 0.2, phaseResolver(0, 1), loopCycle, loopTotalCycles, loopProgress, overallProgress, defaultEyes)
  }

  const segCount = poses.length - 1
  const weights: number[] = []
  let weightSum = 0
  for (let i = 0; i < segCount; i++) {
    const w = Math.max(0.15, poses[i + 1].weight ?? 1)
    weights.push(w)
    weightSum += w
  }

  const clampedMs = clamp(localMs, 0, durationMs)
  let accMs = 0
  for (let i = 0; i < segCount; i++) {
    const segMs = (weights[i] / weightSum) * durationMs
    const isLast = i === segCount - 1
    if (clampedMs <= accMs + segMs || isLast) {
      const rawFraction = segMs > 0 ? clamp((clampedMs - accMs) / segMs, 0, 1) : 1
      const targetPose = poses[i + 1]
      const easeKind: EaseKind = targetPose.ease ?? 'smooth'
      return interpolatePosePair(
        poses[i],
        targetPose,
        rawFraction,
        easeKind,
        level,
        segMs / 1000,
        phaseResolver(i, segCount),
        loopCycle,
        loopTotalCycles,
        loopProgress,
        overallProgress,
        defaultEyes,
      )
    }
    accMs += segMs
  }

  const last = poses[poses.length - 1]
  return interpolatePosePair(last, last, 1, 'smooth', level, 0.2, phaseResolver(segCount - 1, segCount), loopCycle, loopTotalCycles, loopProgress, overallProgress, defaultEyes)
}

function sampledFrameToPose(sampled: SampledFrame): TimelinePose {
  const reaches: Reach[] = []
  for (const limb of ALL_LIMBS) {
    const s = sampled.limbs[limb]
    if (s.activity > 0.02) {
      reaches.push([limb, s.dx, s.dy, s.hand, s.bend])
    }
  }
  return {
    limbs: reaches,
    body: { ...sampled.body },
    eyes: sampled.eyes,
    props: sampled.props.map(p => ({ ...p })),
    ease: 'smooth',
    weight: 1,
  }
}

function sampleCoreAt(
  action: IslandGesture,
  timeMs: number,
  level: number,
  sustain: boolean,
  releaseAtMs: number | undefined,
): SampledFrame {
  const tg = action as TimelineGesture
  const frames = tg.frames
  const timing = getTimelineTiming(action)

  if (frames.length === 0) {
    return interpolatePosePair(REST_POSE, REST_POSE, 1, 'smooth', level, 0.2, 'done', 0, 0, 0, 1, action.eyes)
  }

  if (timeMs <= 0) {
    return interpolatePosePair(REST_POSE, REST_POSE, 0, 'smooth', level, 0.2, 'intro', 0, timing.cycles, 0, 0, action.eyes)
  }

  // Fallback for gestures without tailLoop
  if (!timing.hasLoop || !tg.tailLoop) {
    if (timeMs >= timing.totalMs) {
      return interpolatePosePair(REST_POSE, REST_POSE, 1, 'smooth', level, 0.2, 'done', 0, 0, 0, 1, action.eyes)
    }
    const chain: TimelinePose[] = [
      REST_POSE,
      ...frames,
      { ...REST_POSE, ease: 'smooth', weight: 1.15 },
    ]
    const progress = clamp(timeMs / timing.totalMs, 0, 1)
    return sampleWeightedChain(
      chain,
      timeMs,
      timing.totalMs,
      level,
      (segIdx, totalSegs) => (segIdx === 0 ? 'intro' : segIdx === totalSegs - 1 ? 'outro' : 'main'),
      0,
      0,
      0,
      progress,
      action.eyes,
    )
  }

  const loop = tg.tailLoop
  const startIndex = clamp(loop.startIndex, 0, frames.length - 1)
  const endIndex = clamp(Math.max(startIndex, loop.endIndex), startIndex, frames.length - 1)
  const postLoopFrames = frames.slice(endIndex + 1)

  // Handle graceful release when sustain was active and releaseAtMs was triggered
  if (releaseAtMs !== undefined && timeMs > releaseAtMs) {
    const releaseStartSample = sampleCoreAt(action, Math.max(0, releaseAtMs), level, true, undefined)
    const capturedPose = sampledFrameToPose(releaseStartSample)
    const outroChain: TimelinePose[] = [
      capturedPose,
      ...postLoopFrames,
      { ...REST_POSE, ease: 'smooth', weight: 1.2, eyes: 'content' },
    ]
    const elapsedOutro = timeMs - releaseAtMs
    if (elapsedOutro >= timing.outroMs) {
      return interpolatePosePair(REST_POSE, REST_POSE, 1, 'smooth', level, 0.2, 'done', releaseStartSample.loopCycle, timing.cycles, 1, 1, 'content')
    }
    return sampleWeightedChain(
      outroChain,
      elapsedOutro,
      timing.outroMs,
      level,
      () => 'outro',
      releaseStartSample.loopCycle,
      timing.cycles,
      1,
      clamp(0.82 + 0.18 * (elapsedOutro / timing.outroMs), 0, 1),
      action.eyes,
    )
  }

  // Stage 1 & 2: Intro + Main Act (0 -> loopStartMs), ending strictly at frames[startIndex]
  if (timeMs < timing.loopStartMs) {
    const introMainChain: TimelinePose[] = [REST_POSE, ...frames.slice(0, startIndex + 1)]
    const progress = clamp(timeMs / timing.totalMs, 0, 1)
    return sampleWeightedChain(
      introMainChain,
      timeMs,
      timing.introMainMs,
      level,
      segIdx => (segIdx === 0 ? 'intro' : 'main'),
      0,
      timing.cycles,
      0,
      progress,
      action.eyes,
    )
  }

  // Stage 3: Tail Loop (closed periodic loop starting and ending at frames[startIndex])
  const inLoopMs = timeMs - timing.loopStartMs
  const rawLoopFrames = frames.slice(startIndex, endIndex + 1)
  const loopChain: TimelinePose[] =
    rawLoopFrames.length === 1
      ? [rawLoopFrames[0], createBreathingCompanion(rawLoopFrames[0], level), { ...rawLoopFrames[0], ease: 'sine', weight: 1 }]
      : [...rawLoopFrames, { ...rawLoopFrames[0], ease: rawLoopFrames[0].ease ?? 'sine', weight: rawLoopFrames[0].weight ?? 1 }]

  if (sustain || inLoopMs < timing.loopTotalMs) {
    const cycleIndex = Math.floor(inLoopMs / timing.cycleMs) + 1
    const localCycleMs = ((inLoopMs % timing.cycleMs) + timing.cycleMs) % timing.cycleMs
    const loopProgress = localCycleMs / timing.cycleMs
    const overallProgress = sustain
      ? 0.65 + 0.15 * Math.sin((2 * Math.PI * inLoopMs) / timing.cycleMs)
      : clamp(timeMs / timing.totalMs, 0, 1)

    const sampled = sampleWeightedChain(
      loopChain,
      localCycleMs,
      timing.cycleMs,
      level,
      () => 'tailLoop',
      cycleIndex,
      timing.cycles,
      loopProgress,
      overallProgress,
      action.eyes,
    )

    if (sustain) {
      // Gentle organic micro-breathing during long sustain so repeated loops never feel robotic
      const slowWave = Math.sin((2 * Math.PI * inLoopMs) / (timing.cycleMs * 2.5))
      const isL1 = level === 1
      sampled.body = {
        sway: clamp(sampled.body.sway + slowWave * 0.6, isL1 ? -12 : -6, isL1 ? 12 : 6),
        lift: clamp(sampled.body.lift + (isL1 ? Math.abs(slowWave) * 0.8 : -Math.abs(slowWave) * 0.8), isL1 ? -2 : -8, isL1 ? 12 : 5),
        tilt: clamp(sampled.body.tilt + slowWave * 0.35, isL1 ? -7 : -4, isL1 ? 7 : 4),
        squash: sampled.body.squash,
      }
    }
    return sampled
  }

  // Stage 4: Outro (starts strictly at frames[startIndex], runs postLoopFrames -> REST_POSE)
  const inOutroMs = inLoopMs - timing.loopTotalMs
  if (inOutroMs < timing.outroMs) {
    const outroChain: TimelinePose[] = [
      frames[startIndex],
      ...postLoopFrames,
      { ...REST_POSE, ease: 'smooth', weight: 1.2 },
    ]
    const progress = clamp(timeMs / timing.totalMs, 0, 1)
    return sampleWeightedChain(
      outroChain,
      inOutroMs,
      timing.outroMs,
      level,
      () => 'outro',
      timing.cycles,
      timing.cycles,
      1,
      progress,
      action.eyes,
    )
  }

  return interpolatePosePair(REST_POSE, REST_POSE, 1, 'smooth', level, 0.2, 'done', timing.cycles, timing.cycles, 1, 1, 'content')
}

function resolveAutoExpression(action: IslandGesture, base: SampledFrame, lookahead: SampledFrame): EyeExpression {
  const tg = action as TimelineGesture
  // Respect explicit per-frame eye expression if authored
  const startIdx = tg.tailLoop?.startIndex ?? 0
  if (lookahead.eyes && lookahead.eyes !== action.eyes) {
    return lookahead.eyes
  }
  const sleepy = action.eyes === 'sleep' || action.eyes === 'sleepy'
  if (base.phase === 'intro') {
    if (sleepy) return 'sleepy'
    const hasProp = tg.frames.some(f => Boolean(f.prop || (f.props && f.props.length > 0)))
    return hasProp ? 'focused' : 'curious'
  }
  if (base.phase === 'outro' && base.progress > 0.88) {
    if (sleepy) return tg.frames.length - 1 > (tg.tailLoop?.endIndex ?? startIdx) ? lookahead.eyes : 'sleepy'
    if (['happy', 'love', 'joy', 'excited'].includes(action.eyes)) return 'happy'
    if (['worried', 'guilty', 'sad'].includes(action.eyes)) return 'sad'
    return 'content'
  }
  if (base.phase === 'done') {
    return sleepy ? 'sleepy' : 'content'
  }
  if (action.id === '051' && lookahead.props.length > 0 && base.phase === 'main') {
    return 'surprised'
  }
  return lookahead.eyes || action.eyes
}

export function sampleGestureTimeline(
  action: IslandGesture,
  timeMs: number,
  options: SampleOptions = {},
): SampledFrame {
  const level = options.level ?? (action.id.startsWith('L1-') ? 1 : 3)
  const reduced = options.reduced ?? false
  const sustain = Boolean(options.sustain && (action as TimelineGesture).tailLoop?.sustain)

  if (reduced) {
    const tg = action as TimelineGesture
    const repIdx = findRepresentativePoseIndex(action)
    const repPose = tg.frames[repIdx] ?? REST_POSE
    const staticSample = interpolatePosePair(
      repPose,
      repPose,
      1,
      'linear',
      level,
      1,
      'main',
      1,
      tg.tailLoop?.cycles ?? 0,
      0,
      0.5,
      repPose.eyes ?? action.eyes,
    )
    // Reduced motion contract: zero body displacement & zero velocity
    staticSample.body = { ...ZERO_BODY }
    for (const limb of ALL_LIMBS) {
      staticSample.limbs[limb].vx = 0
      staticSample.limbs[limb].vy = 0
    }
    staticSample.props = staticSample.props.map(sprite => ({ ...sprite, fx: undefined }))
    staticSample.gazeProp = staticSample.props[0]
    return staticSample
  }

  const base = sampleCoreAt(action, timeMs, level, sustain, options.releaseAtMs)
  const timing = getTimelineTiming(action)
  const maxTime = sustain && options.releaseAtMs === undefined
    ? timeMs + EYE_ANTICIPATION_MS
    : options.releaseAtMs !== undefined
      ? options.releaseAtMs + timing.outroMs
      : timing.totalMs
  const lookaheadTime = Math.min(maxTime, Math.max(0, timeMs) + EYE_ANTICIPATION_MS)
  const lookahead = sampleCoreAt(action, lookaheadTime, level, sustain, options.releaseAtMs)

  return {
    ...base,
    eyes: resolveAutoExpression(action, base, lookahead),
    gazeProp: lookahead.gazeProp ?? base.gazeProp,
    leadLimb: lookahead.leadLimb ?? base.leadLimb,
  }
}
