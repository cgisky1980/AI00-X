import type { EyeExpression } from '../components/activities/IslandEyes'
import type { IslandEmotion } from './islandEmotion'
import type { BodyPose, EaseKind, PropFxKind, PropSprite, TailLoopSpec, TimelineGesture, TimelinePose } from './islandGestureTimeline'

export type Limb = 'left' | 'right' | 'leftFoot' | 'rightFoot'
export type Hand = 'palm' | 'fist' | 'point' | 'pinch' | 'peace' | 'thumb'
export type Prop =
  | 'flower' | 'bouquet' | 'heart' | 'star' | 'note' | 'lens' | 'gift'
  | 'flag' | 'umbrella' | 'bubble' | 'hat' | 'check' | 'block' | 'clock'
  | 'cloth' | 'cup' | 'book' | 'guitar' | 'drum' | 'mic' | 'cake'
  | 'confetti' | 'snow' | 'lantern' | 'moon' | 'sprout' | 'box'

export type Reach = readonly [Limb, number, number, Hand?, number?]

export interface Pose {
  limbs: readonly Reach[]
  prop?: Prop
  hand?: 'left' | 'right'
  lift?: number
  weight?: number
  ease?: EaseKind
  body?: BodyPose
  eyes?: EyeExpression
  props?: readonly PropSprite[]
}

export interface IslandGesture {
  id: string
  name: string
  frames: readonly Pose[]
  duration: number
  eyes: EyeExpression
  tailLoop?: TailLoopSpec
  outroMs?: number
}

const l = (x: number, y: number, hand: Hand = 'palm', bend = 0): Reach => ['left', x, y, hand, bend]
const r = (x: number, y: number, hand: Hand = 'palm', bend = 0): Reach => ['right', x, y, hand, bend]
const lf = (x: number, y: number): Reach => ['leftFoot', x, y]
const rf = (x: number, y: number): Reach => ['rightFoot', x, y]
const p = (...limbs: Reach[]): TimelinePose => ({ limbs })
const pair = (x: number, y: number, hand: Hand = 'palm', bend = 0) => [l(x, y, hand, bend), r(-x, y, hand, -bend)] as const

function pose(
  limbs: readonly Reach[],
  opts: {
    ease?: EaseKind
    weight?: number
    body?: BodyPose
    eyes?: EyeExpression
    props?: readonly PropSprite[]
    prop?: Prop
    hand?: 'left' | 'right'
    lift?: number
  } = {},
): TimelinePose {
  const firstProp = opts.props?.[0]
  return {
    limbs,
    ease: opts.ease,
    weight: opts.weight,
    body: opts.body,
    eyes: opts.eyes,
    props: opts.props,
    prop: opts.prop ?? firstProp?.kind,
    hand: opts.hand ?? (firstProp?.anchor === 'right' ? 'right' : firstProp ? 'left' : undefined),
    lift: opts.lift ?? (firstProp ? Math.round(-(firstProp.y ?? 0)) : undefined),
  }
}

function sprite(
  kind: Prop,
  anchor: 'left' | 'right' | 'body' | 'free',
  y: number,
  extra: Omit<PropSprite, 'kind' | 'anchor' | 'y'> = {},
): PropSprite {
  return { kind, anchor, y, ...extra }
}

function withProp(prop: Prop, hand: 'left' | 'right', lift: number, ...limbs: Reach[]): TimelinePose {
  return { limbs, prop, hand, lift }
}

function showpiece(
  id: string,
  name: string,
  eyes: EyeExpression,
  introMainMs: number,
  tailLoop: TailLoopSpec,
  frames: readonly TimelinePose[],
  outroMs?: number,
): TimelineGesture {
  const postFrames = Math.max(0, frames.length - 1 - tailLoop.endIndex)
  const resolvedOutro = outroMs ?? (620 + postFrames * 360)
  const duration = introMainMs + tailLoop.cycles * tailLoop.cycleMs + resolvedOutro
  return {
    id,
    name,
    eyes,
    duration,
    frames,
    tailLoop,
    outroMs: resolvedOutro,
  }
}

const DEFAULT_PROP_FX: Partial<Record<Prop, PropFxKind>> = {
  flower: 'sparkle',
  bouquet: 'sparkle',
  heart: 'pulse',
  star: 'sparkle',
  gift: 'sparkle',
  bubble: 'float',
  hat: 'sparkle',
  check: 'sparkle',
  cup: 'steam',
  guitar: 'notes',
  drum: 'notes',
  mic: 'notes',
  cake: 'sparkle',
  confetti: 'confetti',
  snow: 'float',
  lantern: 'sparkle',
  moon: 'sparkle',
  sprout: 'sparkle',
}

interface ActPreset {
  mainEase: EaseKind
  loopEase: EaseKind
  cycles: number
  cycleMs: number
  introBaseMs: number
  sustainIds?: readonly string[]
  rhythmNotes?: boolean
}

function presetForId(id: string): ActPreset {
  if (id.startsWith('L1-')) {
    return { mainEase: 'spring', loopEase: 'sine', cycles: 2, cycleMs: 880, introBaseMs: 1650 }
  }
  const num = Number.parseInt(id, 10)
  if (num <= 10) return { mainEase: 'overshoot', loopEase: 'sine', cycles: 3, cycleMs: 820, introBaseMs: 1450 }
  if (num <= 20) return { mainEase: 'smooth', loopEase: 'sine', cycles: 2, cycleMs: 960, introBaseMs: 1500, sustainIds: ['012', '014'] }
  if (num <= 30) return { mainEase: 'smooth', loopEase: 'sine', cycles: 3, cycleMs: 920, introBaseMs: 1550, sustainIds: ['022', '024', '027', '029'] }
  if (num <= 40) return { mainEase: 'overshoot', loopEase: 'sine', cycles: 2, cycleMs: 880, introBaseMs: 1550 }
  if (num <= 50) return { mainEase: 'spring', loopEase: 'sine', cycles: 2, cycleMs: 840, introBaseMs: 1550 }
  if (num <= 60) return { mainEase: 'overshoot', loopEase: 'sine', cycles: 3, cycleMs: 900, introBaseMs: 1750 }
  if (num <= 70) return { mainEase: 'overshoot', loopEase: 'sine', cycles: 2, cycleMs: 900, introBaseMs: 1500, sustainIds: ['062', '064'] }
  if (num <= 80) return { mainEase: 'smooth', loopEase: 'sine', cycles: 2, cycleMs: 1020, introBaseMs: 1650, sustainIds: ['078'] }
  if (num <= 90) return { mainEase: 'spring', loopEase: 'sine', cycles: 3, cycleMs: 820, introBaseMs: 1450, rhythmNotes: true }
  return { mainEase: 'overshoot', loopEase: 'sine', cycles: 3, cycleMs: 900, introBaseMs: 1700 }
}

function inferBodyFromLimbs(limbs: readonly Reach[], phaseIndex: number, isAnticipation: boolean, isL1 = false): BodyPose {
  if (isAnticipation) {
    return isL1
      ? { sway: 0, lift: 3.5, tilt: 0, squash: -0.05 }
      : { sway: 0, lift: 1.8, tilt: 0, squash: -0.028 }
  }
  let netX = 0
  let avgY = 0
  let footLift = 0
  for (const [limb, dx, dy] of limbs) {
    if (limb === 'left' || limb === 'right') {
      netX += dx * (isL1 ? 0.16 : 0.08)
      avgY += dy * (isL1 ? 0.12 : 0.06)
    } else {
      footLift += dy * (isL1 ? 0.14 : 0.07)
    }
  }
  if (isL1) {
    // L1 贴在屏幕顶端，向下与左右摆动幅度可以更大，向上限制在 -1.5px 以内避免裁切
    const sway = Math.max(-9.5, Math.min(9.5, Number(netX.toFixed(2))))
    const lift = Math.max(-1.5, Math.min(9.5, Number((Math.max(0, avgY) + footLift * 0.35 + (phaseIndex % 2 === 0 ? 2.2 : 0.6)).toFixed(2))))
    const tilt = Math.max(-6, Math.min(6, Number((sway * 0.62 + (phaseIndex % 2 === 0 ? 1.4 : -1.4)).toFixed(2))))
    const squash = lift > 4 ? -0.048 : Math.abs(sway) > 4 ? 0.04 : 0.02
    return { sway, lift, tilt, squash }
  }
  const sway = Math.max(-4.5, Math.min(4.5, Number(netX.toFixed(2))))
  const lift = Math.max(-5.5, Math.min(3.5, Number((avgY - Math.max(0, footLift * 0.45) - (phaseIndex % 2 === 0 ? 1.2 : 0)).toFixed(2))))
  const tilt = Math.max(-3.2, Math.min(3.2, Number((sway * 0.55 + (phaseIndex % 2 === 0 ? 0.8 : -0.8)).toFixed(2))))
  const squash = lift < -2 ? 0.025 : lift > 1.5 ? -0.022 : 0
  return { sway, lift, tilt, squash }
}

function companionLoopPose(base: TimelinePose, loopEase: EaseKind, addRhythmNotes: boolean): TimelinePose {
  const shifted: Reach[] = base.limbs.map(([limb, dx, dy, hand, bend], idx) => {
    const isFoot = limb.endsWith('Foot')
    const dir = idx % 2 === 0 ? 1 : -1
    return [
      limb,
      dx + (isFoot ? dir * 2.5 : dir * 4),
      dy + (isFoot ? -3.5 : -4.5),
      hand ?? 'palm',
      (bend ?? 0) + dir * 3,
    ] as const
  })
  const b = base.body ?? { sway: 0, lift: 0, tilt: 0, squash: 0 }
  const nextProps = base.props?.map(sp => ({
    ...sp,
    y: (sp.y ?? 0) - 4,
    scale: Number(((sp.scale ?? 1) * 1.07).toFixed(3)),
    rotate: (sp.rotate ?? 0) + 6,
  }))
  return {
    ...base,
    limbs: shifted,
    ease: loopEase,
    weight: 1,
    body: {
      sway: Math.max(-5, Math.min(5, -(b.sway ?? 0) * 0.65 + ((b.sway ?? 0) >= 0 ? -1.4 : 1.4))),
      lift: Math.max(-6, Math.min(4, (b.lift ?? 0) - 2.1)),
      tilt: Math.max(-3.5, Math.min(3.5, -(b.tilt ?? 0) * 0.6 + ((b.tilt ?? 0) >= 0 ? -1.2 : 1.2))),
      squash: 0.02,
    },
    props: nextProps ?? (addRhythmNotes ? [sprite('star', 'body', -20, { scale: 0.55, opacity: 0.85, fx: 'notes' })] : undefined),
  }
}

/**
 * Multi-act theatre gesture builder for general L1/L3 actions (3.9s ~ 5.8s):
 * Adds anticipation weighting, expressive easing, coordinated body micro-motion,
 * automatic prop FX enrichment, and a smooth 2–3 beat tail loop before graceful outro.
 */
function theatre(id: string, name: string, eyes: EyeExpression, baseMotionMs: number, ...rawFrames: TimelinePose[]): TimelineGesture {
  const preset = presetForId(id)
  const enriched: TimelinePose[] = rawFrames.map((frame, idx) => {
    const isFirst = idx === 0
    const propKind = frame.prop
    const fx = propKind ? DEFAULT_PROP_FX[propKind] : undefined
    const props: readonly PropSprite[] | undefined = frame.props
      ?? (propKind
        ? [sprite(propKind, frame.hand ?? 'left', -(frame.lift ?? 0), {
            scale: idx === rawFrames.length - 1 ? 0.92 : 1.04,
            fx,
          })]
        : preset.rhythmNotes && idx >= 1 && idx < rawFrames.length - 1
          ? [sprite('star', 'body', -18, { scale: 0.5, opacity: 0.82, fx: 'notes' })]
          : undefined)

    return {
      ...frame,
      weight: frame.weight ?? (isFirst ? 0.78 : idx === 1 ? 1.15 : 1),
      ease: frame.ease ?? (isFirst ? 'sine' : idx === 1 ? preset.mainEase : preset.loopEase),
      body: frame.body ?? inferBodyFromLimbs(frame.limbs, idx, isFirst, id.startsWith('L1-')),
      props,
    }
  })

  // Pick the expressive climax segment for the 2-3 beat tail loop
  let loopStart = Math.max(1, Math.min(enriched.length - 2, Math.floor(enriched.length / 2)))
  let loopEnd = loopStart
  const propIndices = enriched.map((f, i) => (f.prop || (f.props && f.props.length > 0) ? i : -1)).filter(i => i >= 0)

  if (propIndices.length >= 2) {
    loopStart = propIndices[0]
    loopEnd = propIndices[propIndices.length - 1]
    if (loopEnd - loopStart > 2) loopStart = loopEnd - 1
  } else if (propIndices.length === 1) {
    const pIdx = propIndices[0]
    const companion = companionLoopPose(enriched[pIdx], preset.loopEase, Boolean(preset.rhythmNotes))
    enriched.splice(pIdx + 1, 0, companion)
    loopStart = pIdx
    loopEnd = pIdx + 1
  } else if (enriched.length >= 4) {
    loopStart = Math.max(1, enriched.length - 3)
    loopEnd = enriched.length - 2
    if (
      JSON.stringify(enriched[loopStart].limbs) === JSON.stringify(enriched[loopEnd].limbs)
    ) {
      enriched[loopEnd] = companionLoopPose(enriched[loopStart], preset.loopEase, Boolean(preset.rhythmNotes))
    }
  } else if (enriched.length >= 2) {
    const peakIdx = Math.min(enriched.length - 1, 1)
    enriched.splice(peakIdx + 1, 0, companionLoopPose(enriched[peakIdx], preset.loopEase, Boolean(preset.rhythmNotes)))
    loopStart = peakIdx
    loopEnd = peakIdx + 1
  }

  const introMainMs = Math.max(preset.introBaseMs, Math.round(baseMotionMs * 1.12))
  const sustain = preset.sustainIds?.includes(id) ?? false
  const tailLoop: TailLoopSpec = {
    startIndex: loopStart,
    endIndex: loopEnd,
    cycles: preset.cycles,
    cycleMs: preset.cycleMs,
    sustain: sustain || undefined,
  }
  const postFrames = Math.max(0, enriched.length - 1 - loopEnd)
  const outroMs = 620 + postFrames * 300
  const duration = introMainMs + tailLoop.cycles * tailLoop.cycleMs + outroMs

  return {
    id,
    name,
    eyes,
    duration,
    frames: enriched,
    tailLoop,
    outroMs,
  }
}

const beat = (a: TimelinePose, b: TimelinePose) => [
  { ...a, ease: 'sine' as const },
  { ...b, ease: 'sine' as const },
]

// ============================================================================
// Handcrafted Multi-Act Showpiece Gestures (4.3s ~ 6.4s)
// ============================================================================

const G_001 = showpiece(
  '001', '挥手', 'happy', 1560,
  { startIndex: 2, endIndex: 3, cycles: 3, cycleMs: 840 },
  [
    pose([l(5, 11, 'fist'), rf(4, 5)], { ease: 'sine', weight: 0.72, eyes: 'curious', body: { sway: 1.5, lift: 1.5, tilt: 1.6, squash: -0.025 } }),
    pose([l(-26, -24, 'palm', -10), lf(-7, 11), rf(6, 7)], { ease: 'overshoot', weight: 1.2, eyes: 'excited', body: { sway: -3.2, lift: -3.5, tilt: -2.8, squash: 0.03 } }),
    pose([l(-15, -26, 'palm', -11), lf(-6, 10), rf(6, 8)], { ease: 'sine', weight: 1, eyes: 'happy', body: { sway: -1.6, lift: -2.2, tilt: -1.8, squash: 0.015 } }),
    pose([l(-28, -18, 'palm', -3), lf(-8, 12), rf(5, 7)], { ease: 'sine', weight: 1, eyes: 'happy', body: { sway: -3.6, lift: -1.2, tilt: -3.1, squash: -0.01 } }),
    pose([l(-12, -8, 'palm', 4), rf(6, 8)], { ease: 'smooth', weight: 0.9, eyes: 'content', body: { sway: -0.8, lift: 0, tilt: -0.6, squash: 0 } }),
  ],
)

const G_005 = showpiece(
  '005', '双手比心', 'love', 1820,
  { startIndex: 2, endIndex: 3, cycles: 3, cycleMs: 960 },
  [
    pose([...pair(-20, -6, 'fist', 8), lf(-5, 5), rf(5, 5)], { ease: 'sine', weight: 0.78, eyes: 'curious', body: { lift: 2, squash: -0.035 } }),
    pose([...pair(45, -17, 'pinch', 14), lf(-6, 7), rf(6, 7)], {
      ease: 'overshoot', weight: 1.25, eyes: 'surprised',
      body: { lift: -4.2, squash: 0.038 },
      props: [sprite('heart', 'left', -12, { scale: 1.18, fx: 'sparkle' })],
    }),
    pose([...pair(45, -15, 'pinch', 13), lf(-6, 6), rf(7, 7)], {
      ease: 'sine', weight: 1, eyes: 'love',
      body: { sway: -2.2, lift: -2.4, tilt: -2.2, squash: 0.018 },
      props: [sprite('heart', 'left', -10, { scale: 1.04, rotate: -5, fx: 'pulse' })],
    }),
    pose([...pair(46, -18, 'pinch', 15), lf(-7, 7), rf(6, 6)], {
      ease: 'sine', weight: 1, eyes: 'love',
      body: { sway: 2.2, lift: -3.6, tilt: 2.2, squash: 0.026 },
      props: [sprite('heart', 'left', -14, { scale: 1.2, rotate: 5, fx: 'pulse' })],
    }),
    pose([l(32, -16, 'palm', 10), r(-32, -16, 'palm', -10), lf(-4, 6), rf(4, 6)], {
      ease: 'smooth', weight: 0.95, eyes: 'shy',
      body: { lift: 1, tilt: -1.5, squash: -0.015 },
    }),
  ],
)

const G_011 = showpiece(
  '011', '托腮听', 'focused', 1480,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 1060, sustain: true },
  [
    pose([l(10, 7, 'fist'), r(-8, 8, 'palm')], { ease: 'sine', weight: 0.75, eyes: 'curious', body: { sway: -1, lift: 1, tilt: -1 } }),
    pose([l(24, -18, 'fist', 16), r(-6, 10, 'palm', 5), lf(-5, 9), rf(6, 12)], {
      ease: 'smooth', weight: 1.1, eyes: 'focused',
      body: { sway: -2.2, lift: -1.2, tilt: -2.4, squash: -0.01 },
    }),
    pose([l(26, -20, 'fist', 17), r(-4, 8, 'palm', 6), lf(-7, 12), rf(5, 8)], {
      ease: 'sine', weight: 1, eyes: 'focused',
      body: { sway: -1.4, lift: 0.6, tilt: -1.5, squash: -0.02 },
    }),
    pose([l(17, -10, 'palm', 9)], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

const G_013 = showpiece(
  '013', '摊掌说明', 'content', 1440,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 980, sustain: true },
  [
    pose([l(8, 10, 'fist'), r(6, 12, 'palm')], { ease: 'sine', weight: 0.75, eyes: 'focused', body: { lift: 1.2, squash: -0.02 } }),
    pose([l(-28, -17, 'palm', 10), r(16, 4, 'palm', -6), lf(-6, 10)], {
      ease: 'overshoot', weight: 1.15, eyes: 'content',
      body: { sway: -2.4, lift: -2, tilt: -1.8, squash: 0.018 },
    }),
    pose([l(-22, -9, 'palm', 7), r(22, -6, 'palm', -8), rf(6, 10)], {
      ease: 'sine', weight: 1, eyes: 'content',
      body: { sway: 1.6, lift: -0.8, tilt: 1.4, squash: 0.008 },
    }),
    pose([l(-14, -3, 'palm', 5)], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

const G_021 = showpiece(
  '021', '摸下巴', 'thinking', 1520,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 1080, sustain: true },
  [
    pose([l(6, 9, 'pinch'), r(-10, 8, 'fist')], { ease: 'sine', weight: 0.78, eyes: 'curious', body: { lift: 1.2, tilt: 1 } }),
    pose([l(27, -15, 'pinch', 15), r(-20, 4, 'fist', -9), lf(-5, 10)], {
      ease: 'smooth', weight: 1.15, eyes: 'thinking',
      body: { sway: 1.8, lift: -1.8, tilt: 2.2, squash: 0.012 },
    }),
    pose([l(31, -18, 'pinch', 14), r(-22, 2, 'fist', -10), rf(6, 11)], {
      ease: 'sine', weight: 1, eyes: 'thinking',
      body: { sway: -1.2, lift: -2.6, tilt: 1.1, squash: 0.02 },
    }),
    pose([l(18, -7, 'fist', 9)], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

const G_028 = showpiece(
  '028', '绕圈推演', 'thinking', 1460,
  { startIndex: 1, endIndex: 4, cycles: 3, cycleMs: 1020, sustain: true },
  [
    pose([l(-6, 4, 'fist'), r(10, 9, 'palm')], { ease: 'sine', weight: 0.72, eyes: 'focused', body: { lift: 1.2, squash: -0.02 } }),
    pose([l(-18, -25, 'point', -8), r(14, 6, 'fist')], { ease: 'sine', weight: 1, eyes: 'thinking', body: { sway: -1.6, lift: -2.4, tilt: -1.6 } }),
    pose([l(-34, -10, 'point', -4), r(15, 7, 'fist')], { ease: 'sine', weight: 1, eyes: 'thinking', body: { sway: -2.8, lift: -1, tilt: -2.2 } }),
    pose([l(-18, 5, 'point', 6), r(14, 8, 'fist')], { ease: 'sine', weight: 1, eyes: 'focused', body: { sway: -1.2, lift: 0.8, tilt: -0.8 } }),
    pose([l(-4, -10, 'point', 8), r(13, 6, 'fist')], { ease: 'sine', weight: 1, eyes: 'thinking', body: { sway: 0.6, lift: -1.2, tilt: 0.6 } }),
    pose([l(-12, -8, 'palm')], { ease: 'smooth', weight: 0.8, eyes: 'content' }),
  ],
)

const G_031 = showpiece(
  '031', '双拳庆祝', 'joy', 1650,
  { startIndex: 2, endIndex: 3, cycles: 3, cycleMs: 840 },
  [
    pose([...pair(-10, 16, 'fist', 8), lf(-8, 5), rf(8, 5)], {
      ease: 'sine', weight: 0.82, eyes: 'focused',
      body: { lift: 3.6, squash: -0.052 },
    }),
    pose([...pair(-27, -34, 'fist', -8), lf(-11, 24), rf(11, 24)], {
      ease: 'overshoot', weight: 1.25, eyes: 'excited',
      body: { lift: -6.8, squash: 0.052 },
      props: [sprite('star', 'body', -28, { scale: 0.85, fx: 'sparkle' })],
    }),
    pose([l(-28, -32, 'fist', -9), r(22, -21, 'fist', 6), lf(-10, 18), rf(6, 9)], {
      ease: 'spring', weight: 1, eyes: 'joy',
      body: { sway: -2.4, lift: -4.2, tilt: -2.4, squash: 0.025 },
      props: [sprite('star', 'left', -16, { scale: 0.72, fx: 'sparkle' })],
    }),
    pose([l(-22, -21, 'fist', -6), r(28, -32, 'fist', 9), lf(-6, 9), rf(10, 18)], {
      ease: 'spring', weight: 1, eyes: 'joy',
      body: { sway: 2.4, lift: -4.2, tilt: 2.4, squash: 0.025 },
      props: [sprite('star', 'right', -16, { scale: 0.72, fx: 'sparkle' })],
    }),
    pose([l(-16, -4, 'palm'), r(16, -4, 'palm'), lf(-5, 9), rf(5, 9)], {
      ease: 'spring', weight: 0.95, eyes: 'happy',
      body: { lift: 0.8, squash: -0.015 },
    }),
  ],
)

const G_036 = showpiece(
  '036', '挠头道歉', 'guilty', 1520,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 860 },
  [
    pose([l(5, 6, 'fist'), r(-8, 12, 'palm'), lf(4, 8), rf(-4, 8)], {
      ease: 'sine', weight: 0.8, eyes: 'worried',
      body: { lift: 2.2, tilt: -1.8, squash: -0.03 },
    }),
    pose([l(16, -36, 'pinch', -18), r(-16, 10, 'palm', 8), lf(6, 10), rf(-5, 7)], {
      ease: 'overshoot', weight: 1.1, eyes: 'guilty',
      body: { sway: -1.8, lift: 1.2, tilt: -2.8, squash: -0.02 },
    }),
    pose([l(26, -32, 'pinch', -15), r(-14, 13, 'palm', 8), lf(4, 7), rf(-7, 11)], {
      ease: 'sine', weight: 1, eyes: 'guilty',
      body: { sway: -0.8, lift: 2, tilt: -1.8, squash: -0.028 },
    }),
    pose([...pair(38, -8, 'palm', 10)], {
      ease: 'smooth', weight: 1, eyes: 'pleading',
      body: { lift: 1.5, squash: -0.015 },
    }),
  ],
)

const G_045 = showpiece(
  '045', '小跳', 'joy', 1680,
  { startIndex: 2, endIndex: 3, cycles: 3, cycleMs: 820 },
  [
    pose([...pair(6, 12, 'fist'), lf(-4, 4), rf(4, 4)], {
      ease: 'sine', weight: 0.82, eyes: 'excited',
      body: { lift: 3.8, squash: -0.055 },
    }),
    pose([...pair(-24, -22, 'palm', -8), lf(-11, 31), rf(10, 25)], {
      ease: 'overshoot', weight: 1.2, eyes: 'joy',
      body: { lift: -7.4, tilt: -1.5, squash: 0.055 },
    }),
    pose([l(-18, -14, 'palm', -5), r(20, -18, 'palm', 6), lf(-7, 12), rf(12, 26)], {
      ease: 'spring', weight: 1, eyes: 'joy',
      body: { sway: -2, lift: -4.2, tilt: -2, squash: 0.028 },
    }),
    pose([l(-20, -18, 'palm', -6), r(18, -14, 'palm', 5), lf(-12, 26), rf(7, 12)], {
      ease: 'spring', weight: 1, eyes: 'joy',
      body: { sway: 2, lift: -4.2, tilt: 2, squash: 0.028 },
    }),
    pose([lf(-6, 9), rf(6, 9)], {
      ease: 'bounce', weight: 0.95, eyes: 'happy',
      body: { lift: 1.2, squash: -0.02 },
    }),
  ],
)

const G_051 = showpiece(
  '051', '手中变出一朵花', 'love', 2180,
  { startIndex: 3, endIndex: 4, cycles: 3, cycleMs: 960 },
  [
    pose([l(-26, -6, 'palm', 6), r(18, 4, 'palm', -4)], {
      ease: 'smooth', weight: 0.9, eyes: 'curious',
      body: { sway: -1.8, tilt: -1.5 },
    }),
    pose([l(22, 2, 'pinch', 12), r(-22, -4, 'point', -10), lf(-4, 6)], {
      ease: 'sine', weight: 0.95, eyes: 'focused',
      body: { lift: 2.2, squash: -0.038 },
      props: [sprite('star', 'left', -8, { scale: 0.62, fx: 'sparkle' })],
    }),
    pose([l(-32, -16, 'pinch', 14), r(14, -4, 'palm'), lf(-8, 8), rf(6, 6)], {
      ease: 'overshoot', weight: 1.3, eyes: 'surprised',
      body: { sway: -3.2, lift: -4.5, tilt: -2.8, squash: 0.04 },
      props: [sprite('flower', 'left', -20, { scale: 1.22, rotate: -6, fx: 'sparkle' })],
    }),
    pose([l(-29, -15, 'pinch', 12), r(14, 2, 'palm'), lf(-7, 7), rf(6, 6)], {
      ease: 'sine', weight: 1, eyes: 'love',
      body: { sway: -2.4, lift: -2.2, tilt: -2.2, squash: 0.016 },
      props: [sprite('flower', 'left', -18, { scale: 1.08, rotate: -7, fx: 'sparkle' })],
    }),
    pose([l(-25, -12, 'pinch', 10), r(16, -2, 'palm'), lf(-5, 6), rf(7, 7)], {
      ease: 'sine', weight: 1, eyes: 'love',
      body: { sway: -0.8, lift: -3.2, tilt: 1.2, squash: 0.024 },
      props: [sprite('flower', 'left', -21, { scale: 1.14, rotate: 6, fx: 'sparkle' })],
    }),
    pose([l(-10, 4, 'pinch', 6)], {
      ease: 'smooth', weight: 0.9, eyes: 'happy',
      props: [sprite('flower', 'left', -8, { scale: 0.72, opacity: 0.65 })],
    }),
  ],
)

const G_054 = showpiece(
  '054', '抛接星星', 'excited', 2150,
  { startIndex: 4, endIndex: 5, cycles: 3, cycleMs: 880 },
  [
    pose([l(22, 6, 'palm', 8), r(-14, 8, 'palm'), lf(-5, 5)], {
      ease: 'sine', weight: 0.8, eyes: 'focused',
      body: { sway: -1.8, lift: 2.4, tilt: -1.8, squash: -0.035 },
      props: [sprite('star', 'left', -8, { scale: 0.95 })],
    }),
    pose([l(32, -14, 'palm', 10), r(-22, -6, 'palm')], {
      ease: 'snap', weight: 0.95, eyes: 'surprised',
      body: { sway: -1, lift: -4.2, tilt: -1, squash: 0.04 },
      props: [sprite('star', 'body', -48, { x: -16, scale: 1.15, rotate: 90, fx: 'spin' })],
    }),
    pose([l(16, -8, 'palm'), r(-32, -16, 'palm', -10)], {
      ease: 'linear', weight: 0.95, eyes: 'excited',
      body: { sway: 1.6, lift: -5.2, tilt: 1.8, squash: 0.032 },
      props: [sprite('star', 'body', -54, { x: 18, scale: 1.2, rotate: 210, fx: 'spin' })],
    }),
    pose([l(8, 4, 'palm'), r(-36, 4, 'fist', -10), rf(7, 8)], {
      ease: 'spring', weight: 1.15, eyes: 'joy',
      body: { sway: 3.4, lift: 2, tilt: 2.8, squash: -0.032 },
      props: [sprite('star', 'right', -10, { scale: 1.08, rotate: 360, fx: 'sparkle' })],
    }),
    pose([l(10, 2, 'palm'), r(-30, -12, 'palm', -8), rf(6, 7)], {
      ease: 'sine', weight: 1, eyes: 'excited',
      body: { sway: 2.2, lift: -2.4, tilt: 2, squash: 0.02 },
      props: [sprite('star', 'right', -18, { scale: 1.12, rotate: 375, fx: 'sparkle' })],
    }),
    pose([l(14, -2, 'palm'), r(-26, -4, 'pinch', -6), lf(-6, 7)], {
      ease: 'sine', weight: 1, eyes: 'happy',
      body: { sway: 0.8, lift: -0.6, tilt: 0.6, squash: 0.005 },
      props: [sprite('star', 'right', -11, { scale: 1, rotate: 350, fx: 'sparkle' })],
    }),
  ],
)

const G_059 = showpiece(
  '059', '吹泡泡', 'happy', 1880,
  { startIndex: 2, endIndex: 3, cycles: 3, cycleMs: 960 },
  [
    pose([l(24, -14, 'pinch', 14), r(10, 6, 'palm')], {
      ease: 'sine', weight: 0.85, eyes: 'focused',
      body: { lift: 1.5, squash: -0.03 },
      props: [sprite('bubble', 'left', -6, { scale: 0.55, opacity: 0.8 })],
    }),
    pose([l(14, -16, 'pinch', 10), r(16, -6, 'point')], {
      ease: 'overshoot', weight: 1.15, eyes: 'surprised',
      body: { lift: -2.8, tilt: -1.6, squash: 0.03 },
      props: [
        sprite('bubble', 'left', -18, { x: -8, scale: 0.95, fx: 'float' }),
        sprite('bubble', 'body', -26, { x: 14, scale: 0.68, opacity: 0.85, fx: 'float' }),
      ],
    }),
    pose([l(-14, -18, 'pinch', 6), r(24, -20, 'point', -6), lf(-5, 7)], {
      ease: 'sine', weight: 1, eyes: 'happy',
      body: { sway: -1.8, lift: -2.4, tilt: -1.8 },
      props: [
        sprite('bubble', 'left', -28, { x: -6, scale: 1.08, fx: 'float' }),
        sprite('bubble', 'right', -22, { x: -4, scale: 0.74, opacity: 0.88, fx: 'float' }),
      ],
    }),
    pose([l(-18, -12, 'palm', 4), r(28, -24, 'point', -8), rf(6, 7)], {
      ease: 'sine', weight: 1, eyes: 'joy',
      body: { sway: 2, lift: -3.4, tilt: 2 },
      props: [
        sprite('bubble', 'left', -36, { x: 4, scale: 1.14, opacity: 0.92, fx: 'float' }),
        sprite('bubble', 'right', -30, { x: 4, scale: 0.82, opacity: 0.82, fx: 'float' }),
      ],
    }),
    pose([l(-10, -4, 'palm'), r(14, -4, 'palm')], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

const G_061 = showpiece(
  '061', '打勾确认', 'happy', 1520,
  { startIndex: 2, endIndex: 3, cycles: 2, cycleMs: 920 },
  [
    pose([l(-8, 6, 'point'), r(10, 8, 'fist')], { ease: 'sine', weight: 0.72, eyes: 'focused', body: { lift: 1.6, squash: -0.025 } }),
    pose([l(-14, 5, 'point', 6), r(12, 6, 'fist')], { ease: 'snap', weight: 0.85, eyes: 'focused', body: { sway: -1.4, tilt: -1.2 } }),
    pose([l(-28, -18, 'point', -8), r(16, -2, 'thumb'), lf(-6, 7)], {
      ease: 'overshoot', weight: 1.2, eyes: 'happy',
      body: { sway: -2.2, lift: -3.2, tilt: -2, squash: 0.03 },
      props: [sprite('check', 'left', -15, { scale: 1.14, fx: 'sparkle' })],
    }),
    pose([l(-24, -15, 'point', -6), r(18, -6, 'thumb'), rf(6, 7)], {
      ease: 'sine', weight: 1, eyes: 'joy',
      body: { sway: -1, lift: -1.8, tilt: -0.8, squash: 0.014 },
      props: [sprite('check', 'left', -18, { scale: 1.04, fx: 'sparkle' })],
    }),
    pose([l(-14, -4, 'palm')], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

const G_063 = showpiece(
  '063', '等你确认', 'pleading', 1520,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 1020, sustain: true },
  [
    pose([r(8, 9, 'fist'), l(-8, 10, 'palm')], { ease: 'sine', weight: 0.78, eyes: 'curious', body: { lift: 1.4, tilt: 1.2 } }),
    pose([r(24, -15, 'point', -8), l(-14, 6, 'palm', 6), lf(-5, 7)], {
      ease: 'overshoot', weight: 1.15, eyes: 'pleading',
      body: { sway: 2.2, lift: -2.2, tilt: 2.5, squash: 0.018 },
      props: [sprite('check', 'right', -15, { scale: 1.05, fx: 'pulse' })],
    }),
    pose([r(21, -11, 'point', -6), l(-16, 2, 'palm', 7), rf(6, 7)], {
      ease: 'sine', weight: 1, eyes: 'pleading',
      body: { sway: 1.1, lift: -0.8, tilt: 1.4, squash: 0.006 },
      props: [sprite('check', 'right', -18, { scale: 1.12, fx: 'pulse' })],
    }),
    pose([r(14, -3, 'palm')], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

const G_071 = showpiece(
  '071', '轻轻伸懒腰', 'relieved', 1860,
  { startIndex: 2, endIndex: 3, cycles: 2, cycleMs: 1040 },
  [
    pose([...pair(12, 10, 'fist', 10), lf(-3, 5), rf(3, 5)], {
      ease: 'sine', weight: 0.9, eyes: 'sleepy',
      body: { lift: 2.6, squash: -0.045 },
    }),
    pose([...pair(-30, -24, 'palm', -8), lf(-10, 20), rf(10, 20)], {
      ease: 'smooth', weight: 1.15, eyes: 'focused',
      body: { lift: -3.8, squash: 0.038 },
    }),
    pose([...pair(-40, -32, 'palm', -12), lf(-13, 25), rf(13, 25)], {
      ease: 'overshoot', weight: 1.1, eyes: 'relieved',
      body: { sway: -1.4, lift: -5.4, tilt: -1.6, squash: 0.052 },
    }),
    pose([...pair(-37, -29, 'fist', -10), lf(-12, 23), rf(12, 23)], {
      ease: 'sine', weight: 1, eyes: 'relieved',
      body: { sway: 1.4, lift: -4.6, tilt: 1.6, squash: 0.044 },
    }),
    pose([...pair(-18, 8, 'palm', 6), lf(-5, 9), rf(5, 9)], {
      ease: 'smooth', weight: 1.1, eyes: 'content',
      body: { lift: 1.4, squash: -0.02 },
    }),
  ],
)

const G_085 = showpiece(
  '085', '弹拨', 'sly', 1580,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 860 },
  [
    pose([l(22, 8, 'fist', 8), r(-14, 4, 'pinch')], {
      ease: 'sine', weight: 0.8, eyes: 'curious',
      body: { sway: -1.5, lift: 1.5, tilt: -1.5, squash: -0.02 },
    }),
    pose([l(41, -1, 'fist', 10), r(-33, -14, 'pinch', -8), lf(-10, 16), rf(5, 6)], {
      ease: 'spring', weight: 1.1, eyes: 'sly',
      body: { sway: -2.6, lift: -2.4, tilt: -2.6, squash: 0.02 },
      props: [sprite('guitar', 'left', -8, { scale: 1.1, rotate: -6, fx: 'notes' })],
    }),
    pose([l(41, 2, 'fist', 10), r(-43, 6, 'palm', -6), lf(-5, 6), rf(10, 16)], {
      ease: 'spring', weight: 1, eyes: 'joy',
      body: { sway: 2.2, lift: 0.8, tilt: 2.2, squash: -0.018 },
      props: [sprite('guitar', 'left', -6, { scale: 1.06, rotate: 4, fx: 'notes' })],
    }),
    pose([l(20, 4, 'palm'), r(-18, 2, 'peace')], {
      ease: 'overshoot', weight: 0.95, eyes: 'happy',
      body: { lift: -1.5, tilt: -1.2 },
    }),
  ],
)

const G_088 = showpiece(
  '088', '转腕跳舞', 'excited', 1560,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 880 },
  [
    pose([l(-10, 6, 'pinch'), r(10, 6, 'pinch'), lf(-6, 8)], {
      ease: 'sine', weight: 0.78, eyes: 'happy',
      body: { lift: 2, squash: -0.03 },
    }),
    pose([l(-26, -21, 'pinch', -10), r(18, -8, 'palm', 8), lf(-9, 10), rf(5, 5)], {
      ease: 'overshoot', weight: 1.1, eyes: 'excited',
      body: { sway: -3.4, lift: -3.6, tilt: -3, squash: 0.03 },
      props: [sprite('star', 'body', -24, { x: -12, scale: 0.62, fx: 'notes' })],
    }),
    pose([l(-18, -8, 'palm', -8), r(26, -21, 'pinch', 10), lf(-5, 5), rf(9, 10)], {
      ease: 'overshoot', weight: 1.1, eyes: 'joy',
      body: { sway: 3.4, lift: -3.6, tilt: 3, squash: 0.03 },
      props: [sprite('star', 'body', -24, { x: 12, scale: 0.62, fx: 'notes' })],
    }),
    pose([l(-14, -4, 'peace'), r(14, -4, 'peace')], {
      ease: 'smooth', weight: 0.9, eyes: 'happy',
    }),
  ],
)

const G_091 = showpiece(
  '091', '双手递咖啡', 'content', 1760,
  { startIndex: 2, endIndex: 3, cycles: 3, cycleMs: 960 },
  [
    pose([l(14, 9, 'palm'), r(-14, 9, 'palm')], {
      ease: 'sine', weight: 0.8, eyes: 'curious',
      body: { lift: 1.5, squash: -0.02 },
    }),
    pose([...pair(36, 2, 'fist', 10)], {
      ease: 'smooth', weight: 1, eyes: 'happy',
      body: { lift: -1.5 },
      props: [sprite('cup', 'left', -12, { scale: 0.96, fx: 'steam' })],
    }),
    pose([...pair(44, -13, 'fist', 12), lf(-6, 11), rf(6, 9)], {
      ease: 'overshoot', weight: 1.15, eyes: 'happy',
      body: { sway: -1.4, lift: -2.6, tilt: -1.5, squash: 0.018 },
      props: [sprite('cup', 'left', -18, { scale: 1.08, rotate: -3, fx: 'steam' })],
    }),
    pose([...pair(44, -15, 'fist', 12), lf(-6, 9), rf(6, 11)], {
      ease: 'sine', weight: 1, eyes: 'content',
      body: { sway: 1.4, lift: -3.4, tilt: 1.5, squash: 0.024 },
      props: [sprite('cup', 'left', -20, { scale: 1.12, rotate: 3, fx: 'steam' })],
    }),
    pose([l(22, 2, 'palm'), r(-20, 4, 'palm')], { ease: 'smooth', weight: 0.9, eyes: 'content' }),
  ],
)

const G_092 = showpiece(
  '092', '生日蜡烛', 'joy', 1820,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 920 },
  [
    pose([...pair(28, 4, 'palm', 8), lf(-6, 7)], {
      ease: 'sine', weight: 0.85, eyes: 'excited',
      body: { lift: 1.8, squash: -0.025 },
      props: [sprite('cake', 'left', -12, { scale: 0.92 })],
    }),
    pose([...pair(44, -11, 'palm', 12), lf(-7, 12), rf(7, 10)], {
      ease: 'overshoot', weight: 1.15, eyes: 'love',
      body: { sway: -1.6, lift: -2.6, tilt: -1.6, squash: 0.02 },
      props: [sprite('cake', 'left', -20, { scale: 1.1, rotate: -3, fx: 'sparkle' })],
    }),
    pose([...pair(44, -14, 'palm', 12), lf(-7, 10), rf(7, 12)], {
      ease: 'sine', weight: 1, eyes: 'joy',
      body: { sway: 1.6, lift: -3.6, tilt: 1.6, squash: 0.028 },
      props: [sprite('cake', 'left', -23, { scale: 1.14, rotate: 3, fx: 'sparkle' })],
    }),
    // Post-loop finale: lean in & blow out the candle with rising smoke!
    pose([...pair(40, -8, 'palm', 10), lf(-9, 15), rf(9, 15)], {
      ease: 'snap', weight: 1.15, eyes: 'surprised',
      body: { lift: -4.2, squash: 0.036 },
      props: [sprite('cake', 'left', -16, { scale: 1.06, fx: 'steam' })],
    }),
    pose([...pair(24, 2, 'palm', 6)], {
      ease: 'smooth', weight: 0.95, eyes: 'happy',
      props: [sprite('cake', 'left', -8, { scale: 0.8, opacity: 0.55 })],
    }),
  ],
  1120,
)

const G_093 = showpiece(
  '093', '撒彩纸', 'joy', 1660,
  { startIndex: 2, endIndex: 3, cycles: 3, cycleMs: 880 },
  [
    pose([...pair(-10, 14, 'fist', 8), lf(-6, 5), rf(6, 5)], {
      ease: 'sine', weight: 0.82, eyes: 'excited',
      body: { lift: 3.4, squash: -0.048 },
    }),
    pose([...pair(-30, -30, 'palm', -10), lf(-11, 22), rf(11, 22)], {
      ease: 'overshoot', weight: 1.25, eyes: 'surprised',
      body: { lift: -6.4, squash: 0.05 },
      props: [
        sprite('confetti', 'left', -24, { scale: 1.18, fx: 'confetti' }),
        sprite('confetti', 'right', -24, { scale: 1.12, rotate: 22, fx: 'confetti' }),
      ],
    }),
    pose([l(-28, -22, 'palm', -8), r(24, -16, 'palm', 6), lf(-9, 16), rf(6, 9)], {
      ease: 'sine', weight: 1, eyes: 'joy',
      body: { sway: -2.4, lift: -3.2, tilt: -2.2, squash: 0.02 },
      props: [sprite('confetti', 'body', -26, { x: -10, scale: 1.1, fx: 'confetti' })],
    }),
    pose([l(-24, -16, 'palm', -6), r(28, -22, 'palm', 8), lf(-6, 9), rf(9, 16)], {
      ease: 'sine', weight: 1, eyes: 'joy',
      body: { sway: 2.4, lift: -3.2, tilt: 2.2, squash: 0.02 },
      props: [sprite('confetti', 'body', -22, { x: 10, scale: 1.1, rotate: -18, fx: 'confetti' })],
    }),
    pose([...pair(-16, 2, 'palm')], { ease: 'smooth', weight: 0.9, eyes: 'happy' }),
  ],
)

const G_094 = showpiece(
  '094', '比耶', 'happy', 1480,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 840 },
  [
    pose([r(6, 9, 'fist'), l(-8, 8, 'palm'), lf(-5, 6)], {
      ease: 'sine', weight: 0.76, eyes: 'curious',
      body: { sway: -1.5, lift: 1.8, tilt: -1.4, squash: -0.028 },
    }),
    pose([r(26, -25, 'peace', -8), l(-16, 4, 'fist', 6), lf(-5, 6), rf(8, 8)], {
      ease: 'overshoot', weight: 1.2, eyes: 'happy',
      body: { sway: 2.6, lift: -3.4, tilt: 2.8, squash: 0.032 },
      props: [sprite('star', 'right', -18, { scale: 0.65, fx: 'sparkle' })],
    }),
    pose([r(22, -22, 'peace', -5), l(-14, 7, 'fist', 6), lf(-7, 7), rf(6, 6)], {
      ease: 'sine', weight: 1, eyes: 'joy',
      body: { sway: 1.2, lift: -1.8, tilt: 1.2, squash: 0.015 },
    }),
    pose([r(15, -10, 'peace')], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

// L1 Handcrafted Flagships (positioned at top of screen: larger sway/tilt/downward bounce, zero top-edge clipping)
const GL1_01 = showpiece(
  'L1-01', '脚尖敲两下', 'content', 1580,
  { startIndex: 3, endIndex: 4, cycles: 2, cycleMs: 860 },
  [
    pose([lf(-3, 7)], { ease: 'sine', weight: 0.72, eyes: 'curious', body: { lift: 2.5, tilt: -2.5, squash: -0.03 } }),
    pose([lf(-12, 22), rf(5, 8)], { ease: 'snap', weight: 0.85, eyes: 'focused', body: { sway: -5.5, lift: 4.5, tilt: -5.2, squash: 0.04 } }),
    pose([lf(-6, 4), rf(12, 22)], { ease: 'snap', weight: 0.85, eyes: 'happy', body: { sway: 5.5, lift: 4.5, tilt: 5.2, squash: 0.04 } }),
    pose([lf(-11, 20), rf(6, 7)], { ease: 'sine', weight: 1, eyes: 'content', body: { sway: -4.8, lift: 3.2, tilt: -4.4, squash: 0.025 } }),
    pose([lf(-6, 7), rf(11, 20)], { ease: 'sine', weight: 1, eyes: 'content', body: { sway: 4.8, lift: 3.2, tilt: 4.4, squash: 0.025 } }),
    pose([lf(-5, 9), rf(5, 9)], { ease: 'smooth', weight: 0.8, eyes: 'content' }),
  ],
)

const GL1_02 = showpiece(
  'L1-02', '伸个斜懒腰', 'relieved', 1750,
  { startIndex: 2, endIndex: 3, cycles: 2, cycleMs: 960 },
  [
    pose([l(-6, 8, 'fist'), rf(3, 6)], { ease: 'sine', weight: 0.85, eyes: 'sleepy', body: { lift: 4.5, tilt: 2.5, squash: -0.06 } }),
    pose([l(-28, 4, 'palm'), rf(16, 24)], { ease: 'smooth', weight: 1, eyes: 'focused', body: { sway: -5.2, lift: 5.5, tilt: -4.8, squash: 0.05 } }),
    pose([l(-42, 6, 'palm', -10), rf(24, 32), r(8, 2, 'fist')], {
      ease: 'overshoot', weight: 1.15, eyes: 'relieved',
      body: { sway: -8.5, lift: 7.5, tilt: -6.5, squash: 0.07 },
    }),
    pose([l(-36, 8, 'fist', -8), rf(20, 28), r(6, 3, 'fist')], {
      ease: 'sine', weight: 1, eyes: 'relieved',
      body: { sway: -6.2, lift: 6.2, tilt: -5.2, squash: 0.055 },
    }),
    pose([l(-12, 4, 'palm'), rf(8, 12)], { ease: 'smooth', weight: 1, eyes: 'content' }),
  ],
)

const GL1_03 = showpiece(
  'L1-03', '挂边探头', 'curious', 1600,
  { startIndex: 2, endIndex: 3, cycles: 2, cycleMs: 940 },
  [
    pose([l(-10, 2, 'fist'), r(10, 2, 'fist')], { ease: 'sine', weight: 0.78, eyes: 'curious', body: { lift: 2, squash: -0.03 } }),
    pose([l(-22, -2, 'fist', -10), r(22, -2, 'fist', 10), lf(-8, 16), rf(8, 16)], {
      ease: 'overshoot', weight: 1.15, eyes: 'surprised',
      body: { lift: 7.2, squash: 0.055 },
    }),
    pose([l(-28, 0, 'fist', -10), r(18, -2, 'fist', 10), lf(-10, 18)], {
      ease: 'sine', weight: 1, eyes: 'curious',
      body: { sway: -7.5, lift: 6.4, tilt: -5.5, squash: 0.035 },
    }),
    pose([l(-18, -2, 'fist', -10), r(28, 0, 'fist', 10), rf(10, 18)], {
      ease: 'sine', weight: 1, eyes: 'curious',
      body: { sway: 7.5, lift: 6.4, tilt: 5.5, squash: 0.035 },
    }),
    pose([l(-8, 2, 'palm'), r(8, 2, 'palm')], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

const GL1_04 = showpiece(
  'L1-04', '打瞌睡', 'sleepy', 1480,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 1060 },
  [
    pose([l(-6, 14, 'palm'), r(6, 14, 'palm'), lf(-5, 9), rf(5, 9)], {
      ease: 'smooth', weight: 0.9, eyes: 'sleepy',
      body: { lift: 3.2, tilt: 2.2, squash: -0.03 },
    }),
    pose([l(-8, 19, 'palm'), r(8, 19, 'palm'), lf(-6, 12), rf(6, 12)], {
      ease: 'sine', weight: 1, eyes: 'sleep',
      body: { lift: 2.4, tilt: 2.5, squash: -0.025 },
    }),
    pose([l(-10, 25, 'palm'), r(10, 25, 'palm'), lf(-8, 15), rf(8, 15)], {
      ease: 'bounce', weight: 1.1, eyes: 'sleep',
      body: { lift: 9.5, tilt: 5.8, squash: -0.068 },
    }),
    // Post-loop wake-up startle (rebound sideways/downward, no top-edge clipping)
    pose([...pair(-22, 4, 'palm'), lf(-12, 20), rf(12, 20)], {
      ease: 'overshoot', weight: 1.1, eyes: 'surprised',
      body: { sway: -4.5, lift: -1.5, tilt: -4.5, squash: 0.065 },
    }),
    pose([l(-6, 4, 'palm'), r(6, 4, 'palm')], {
      ease: 'smooth', weight: 0.9, eyes: 'content',
    }),
  ],
  1060,
)

const GL1_06 = showpiece(
  'L1-06', '接住一颗星', 'excited', 1860,
  { startIndex: 3, endIndex: 4, cycles: 2, cycleMs: 920 },
  [
    pose([l(-14, 4, 'palm'), rf(6, 8)], {
      ease: 'sine', weight: 0.8, eyes: 'curious',
      body: { sway: -4.2, lift: 2.8, tilt: -4.2 },
      props: [sprite('star', 'left', 4, { x: -26, scale: 0.84, rotate: -35, fx: 'sparkle' })],
    }),
    pose([l(-32, 6, 'palm', -6), rf(10, 14)], {
      ease: 'snap', weight: 0.95, eyes: 'surprised',
      body: { sway: -7.5, lift: 4.5, tilt: -5.8, squash: 0.045 },
      props: [sprite('star', 'left', 2, { scale: 1.02, rotate: 20, fx: 'sparkle' })],
    }),
    pose([l(-40, 20, 'fist', 8), rf(14, 18)], {
      ease: 'spring', weight: 1.15, eyes: 'excited',
      body: { sway: -8.8, lift: 8.5, tilt: -6.2, squash: -0.055 },
      props: [sprite('star', 'left', -2, { scale: 1.14, rotate: 72, fx: 'sparkle' })],
    }),
    pose([l(-32, 12, 'pinch', 6), lf(-10, 18), rf(8, 10)], {
      ease: 'sine', weight: 1, eyes: 'joy',
      body: { sway: -6.4, lift: 4.2, tilt: -4.6, squash: 0.03 },
      props: [sprite('star', 'left', -6, { scale: 1.08, rotate: 60, fx: 'sparkle' })],
    }),
    pose([l(-26, 16, 'pinch', 5), lf(-7, 9), rf(11, 18)], {
      ease: 'sine', weight: 1, eyes: 'happy',
      body: { sway: -3.2, lift: 5.4, tilt: -2.4, squash: 0.015 },
      props: [sprite('star', 'left', -8, { scale: 1.16, rotate: 82, fx: 'sparkle' })],
    }),
    pose([l(3, 8, 'fist')], { ease: 'smooth', weight: 0.9, eyes: 'content' }),
  ],
)

const GL1_07 = showpiece(
  'L1-07', '藏一朵花', 'shy', 1680,
  { startIndex: 2, endIndex: 3, cycles: 2, cycleMs: 920 },
  [
    pose([l(4, 9, 'fist'), r(11, 4, 'palm')], { ease: 'sine', weight: 0.8, eyes: 'sly', body: { sway: 4.8, lift: 2.2, tilt: 4.5 } }),
    pose([l(-34, 14, 'pinch', 8), lf(-9, 16)], {
      ease: 'overshoot', weight: 1.2, eyes: 'love',
      body: { sway: -7.6, lift: 5.2, tilt: -5.5, squash: 0.045 },
      props: [sprite('flower', 'left', -4, { scale: 1.1, fx: 'sparkle' })],
    }),
    pose([l(-30, 12, 'pinch', 7), lf(-10, 18)], {
      ease: 'sine', weight: 1, eyes: 'shy',
      body: { sway: -6.2, lift: 4.4, tilt: -4.8 },
      props: [sprite('flower', 'left', -4, { scale: 1.04, rotate: -6, fx: 'sparkle' })],
    }),
    pose([l(-25, 15, 'pinch', 6), rf(9, 16)], {
      ease: 'sine', weight: 1, eyes: 'love',
      body: { sway: -3.2, lift: 3.4, tilt: -2.6 },
      props: [sprite('flower', 'left', -6, { scale: 1.12, rotate: 6, fx: 'sparkle' })],
    }),
    pose([l(6, 8, 'fist')], { ease: 'smooth', weight: 0.9, eyes: 'shy', body: { sway: 3.6, lift: 1.8, tilt: 3.4 } }),
  ],
)

const GL1_08 = showpiece(
  'L1-08', '两只手碰拳', 'happy', 1540,
  { startIndex: 2, endIndex: 3, cycles: 2, cycleMs: 840 },
  [
    pose([l(-18, 15, 'fist'), r(18, 15, 'fist')], { ease: 'sine', weight: 0.8, eyes: 'focused', body: { lift: 4.2, squash: -0.055 } }),
    pose([l(44, 24, 'fist', 10), r(-44, 24, 'fist', -10), lf(-8, 16), rf(8, 16)], {
      ease: 'spring', weight: 1.15, eyes: 'excited',
      body: { lift: 7.5, squash: 0.06 },
      props: [sprite('star', 'body', 24, { scale: 0.72, fx: 'sparkle' })],
    }),
    pose([l(38, 20, 'fist', 8), r(-38, 20, 'fist', -8), lf(-9, 18)], {
      ease: 'sine', weight: 1, eyes: 'happy',
      body: { sway: -4.2, lift: 5.5, tilt: -3.8 },
    }),
    pose([l(43, 25, 'fist', 10), r(-43, 25, 'fist', -10), rf(9, 18)], {
      ease: 'spring', weight: 1, eyes: 'joy',
      body: { sway: 4.2, lift: 6.5, tilt: 3.8 },
    }),
    pose([l(14, 12, 'fist'), r(-14, 12, 'fist')], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

const GL1_11 = showpiece(
  'L1-11', '脚尖拨泡泡', 'happy', 1680,
  { startIndex: 2, endIndex: 3, cycles: 3, cycleMs: 880 },
  [
    pose([rf(-2, 10), r(8, 8, 'palm')], { ease: 'sine', weight: 0.78, eyes: 'curious', body: { sway: 4.2, lift: 3.6, tilt: 4.2 } }),
    pose([rf(28, 20), r(22, 16, 'point')], {
      ease: 'overshoot', weight: 1.15, eyes: 'surprised',
      body: { sway: 7.8, lift: 5.4, tilt: 5.8, squash: 0.048 },
      props: [sprite('bubble', 'right', 12, { x: 8, scale: 0.9, fx: 'float' })],
    }),
    pose([rf(20, 16), r(28, 8, 'point'), lf(-7, 12)], {
      ease: 'sine', weight: 1, eyes: 'happy',
      body: { sway: 5.6, lift: 4.2, tilt: 4.4 },
      props: [
        sprite('bubble', 'right', 2, { x: 14, scale: 1.04, fx: 'float' }),
        sprite('bubble', 'right', 14, { x: 4, scale: 0.68, opacity: 0.82, fx: 'float' }),
      ],
    }),
    pose([rf(26, 20), r(32, 4, 'point'), lf(-9, 16)], {
      ease: 'sine', weight: 1, eyes: 'joy',
      body: { sway: 7.4, lift: 6.2, tilt: 5.8 },
      props: [
        sprite('bubble', 'right', -4, { x: 18, scale: 1.1, fx: 'float' }),
        sprite('bubble', 'right', 8, { x: 8, scale: 0.74, opacity: 0.86, fx: 'float' }),
      ],
    }),
    pose([rf(10, 10)], { ease: 'smooth', weight: 0.85, eyes: 'content' }),
  ],
)

// ============================================================================
// Full 100 L3 Gestures + 12 L1 Compact Gestures
// ============================================================================

export const islandGestures: readonly IslandGesture[] = [
  G_001,
  theatre('002', '低位招呼', 'content', 1350,
    p(r(6, 14, 'fist')), ...beat(p(r(18, 8, 'palm', -5), lf(-5, 8)), p(r(32, 4, 'palm', -8), rf(7, 12))), p(r(20, 10, 'pinch'))),
  theatre('003', '双手打招呼', 'excited', 1550,
    p(lf(-7, 7), r(7, 8, 'fist')), p(l(-24, -24, 'palm', -9), r(24, -24, 'palm', 9), lf(-8, 12), rf(8, 12)),
    p(l(-29, -18, 'palm', -5), r(16, -26, 'palm', 10), lf(-9, 13)),
    p(l(-16, -26, 'palm', -10), r(29, -18, 'palm', 5), rf(9, 13)),
    p(l(-18, -9, 'palm'), rf(7, 8))),
  theatre('004', '邀请靠近', 'curious', 1450,
    p(l(-12, 10, 'pinch')), ...beat(p(l(-34, -8, 'palm', 9), lf(-6, 10)), p(l(-15, -16, 'point', -7), rf(6, 10))), p(l(2, -8, 'palm', 8))),
  G_005,
  theatre('006', '单手指尖心', 'shy', 1500,
    p(l(2, 8, 'fist')), p(l(-14, -18, 'pinch', -6)),
    withProp('heart', 'left', 14, l(-27, -25, 'pinch', -8), lf(-8, 13)),
    p(l(-12, -11, 'pinch'), lf(-6, 9))),
  theatre('007', '抱抱', 'love', 1650,
    p(l(-10, 13), r(10, 13)), p(...pair(-34, -14, 'palm', -8), lf(-8, 14), rf(8, 14)),
    p(...pair(48, -6, 'palm', 14)), p(...pair(42, -4, 'fist', 12)), p(l(32, 1), r(-28, 4))),
  theatre('008', '再见', 'content', 1550,
    p(r(8, 6, 'pinch')), p(r(35, -28, 'palm', 10), rf(8, 13)),
    p(r(18, -30, 'palm', 5), lf(-7, 11)), p(r(32, -22, 'palm', 9), rf(8, 12)), p(r(24, -8, 'palm'), lf(-6, 10))),
  theatre('009', '礼貌鞠躬', 'content', 1500,
    p(l(6, 4), rf(5, 9)), p(...pair(14, 10, 'palm', 6)),
    p(...pair(22, 22, 'palm', 10), lf(6, 6), rf(-6, 6)), p(l(10, 14), r(-8, 11))),
  theatre('010', '击掌', 'excited', 1400,
    p(l(7, 12, 'fist'), rf(6, 3)), p(l(-14, -12, 'palm')),
    p(l(-28, -24, 'palm', -8), lf(-7, 8)), p(l(-23, -18, 'palm', -5), rf(6, 7)), p(l(-16, -5, 'palm', 8))),
  G_011,
  theatre('012', '手搭耳侧', 'curious', 1450,
    p(r(9, 3, 'pinch')), p(r(-8, -26, 'palm', -14), lf(-5, 6)),
    p(r(-12, -28, 'palm', -15), rf(6, 7)), p(r(4, -16, 'palm'), rf(5, 6))),
  G_013,
  theatre('014', '并列比较', 'thinking', 1550,
    p(l(-10, 5), r(10, 5)), ...beat(p(l(-24, -18, 'palm', 6), r(22, 4, 'palm', -4), lf(-6, 7)), p(l(-22, 4, 'palm', 4), r(24, -18, 'palm', -6), rf(6, 7))), p(r(18, -10), lf(-5, 6))),
  theatre('015', '数第一点', 'focused', 1400,
    p(r(5, 10, 'fist')), p(r(18, -24, 'point', -6), rf(6, 7)), p(r(16, -21, 'point', -4), lf(-5, 6)), p(r(16, -10, 'point'))),
  theatre('016', '数第二点', 'focused', 1450,
    p(r(7, 6, 'point')), p(r(15, -18, 'peace', -5)), p(r(22, -25, 'peace', -7), rf(6, 7)), p(r(16, -12, 'peace'))),
  theatre('017', '捏出一点点', 'curious', 1400,
    p(l(-12, 2, 'palm')), p(l(-21, -17, 'pinch', -6), lf(-5, 7)), p(l(-16, -15, 'pinch', -4), rf(5, 6)), p(l(-11, -10, 'pinch'))),
  theatre('018', '比划很大', 'excited', 1550,
    p(l(13, 8, 'pinch'), r(-9, 5, 'pinch')), p(...pair(18, -6, 'palm')),
    p(...pair(-38, -10, 'palm', -10), lf(-7, 8), rf(7, 8)), p(l(-26, 1), r(24, -4))),
  theatre('019', '划范围', 'focused', 1550,
    p(l(-12, 2, 'point')), p(l(-28, -8, 'point', -6), lf(-6, 7)),
    p(l(-4, -16, 'point', 4)), p(l(34, -10, 'point', 10), rf(6, 7)), p(l(18, -4, 'pinch'))),
  theatre('020', '总结收手', 'content', 1450,
    p(r(21, 8), l(-11, 5)), p(...pair(-28, -10, 'palm', -6)), p(...pair(24, -3, 'fist', 8)), p(r(-11, 10, 'fist'))),
  G_021,
  theatre('022', '探头看', 'curious', 1550,
    p(rf(7, 6), r(8, 4)), p(r(-6, -18, 'fist', -12)),
    p(r(-14, -26, 'palm', -14), l(-22, -11, 'palm'), lf(-8, 8)), p(r(-4, -12), lf(-6, 7))),
  theatre('023', '左右找', 'suspicious', 1600,
    p(l(3, 5, 'point')), p(l(-24, -19, 'palm', -9), r(16, 4), lf(-7, 8)),
    p(l(16, 4), r(24, -19, 'palm', 9), rf(7, 8)), p(r(16, -7, 'point'))),
  theatre('024', '仰头想', 'thinking', 1500,
    p(r(7, 6, 'fist'), lf(-5, 6)), p(l(16, 0, 'fist'), r(-18, -8, 'fist')),
    p(l(14, -4, 'fist'), r(-22, -16, 'pinch', -10)), p(l(9, -3, 'pinch'))),
  theatre('025', '恍然大悟', 'surprised', 1450,
    p(r(-5, 11, 'fist'), l(6, 10, 'fist')), p(r(12, 2, 'fist')),
    p(r(24, -28, 'point', -8), l(-16, -9, 'palm'), lf(-6, 8), rf(7, 8)), p(r(16, -11, 'point'), rf(6, 6))),
  theatre('026', '掰手指数', 'focused', 1650,
    p(l(18, 6), r(-11, 5, 'pinch')), p(l(36, -12, 'palm', 10), r(-34, -14, 'point', -8)),
    p(l(36, -12, 'peace', 10), r(-41, -4, 'point', -8)), p(l(36, -12, 'thumb', 10), r(-36, -18, 'point', -8)), p(l(24, -4), r(-20, -1, 'fist'))),
  theatre('027', '衡量', 'thinking', 1550,
    p(r(14, 3, 'fist'), l(-8, 8)), ...beat(p(l(-22, -20, 'palm', 6), r(24, 9, 'palm', -6), lf(-6, 11)), p(l(-22, 9, 'palm', 6), r(24, -20, 'palm', -6), rf(6, 11))), p(l(-16, -4), r(17, 6))),
  G_028,
  theatre('029', '翻便笺', 'focused', 1700,
    p(l(13, 10, 'pinch')), withProp('note', 'left', 10, l(37, -6, 'palm', 10), r(-29, 0, 'pinch')),
    withProp('note', 'left', 15, l(37, -7, 'palm', 10), r(-41, -23, 'pinch', -10)), p(r(-20, 4, 'pinch'))),
  theatre('030', '举放大镜', 'curious', 1750,
    p(l(-9, 13, 'pinch'), lf(-6, 5)), withProp('lens', 'left', 12, l(-15, -6, 'fist')),
    withProp('lens', 'left', 17, l(34, -32, 'fist', 14), lf(-8, 14)),
    withProp('lens', 'left', 17, l(16, -26, 'fist', 10), rf(8, 14)), p(l(7, -6, 'fist'))),
  G_031,
  theatre('032', '鼓掌', 'happy', 1500,
    p(l(-16, 7), r(16, 7)), ...beat(p(...pair(26, -10, 'palm', 8), lf(-6, 11)), p(...pair(47, -11, 'palm', 12), rf(6, 11))), p(l(26, -3), r(-20, 2))),
  theatre('033', '竖拇指', 'happy', 1450,
    p(r(4, 9, 'fist')), p(r(18, -16, 'fist', -6)),
    p(r(24, -22, 'thumb', -8), lf(-5, 9), rf(7, 12)), p(r(16, -10, 'thumb'))),
  theatre('034', '敬礼', 'focused', 1450,
    p(r(9, 7, 'fist')), p(r(-14, -33, 'palm', -16), lf(-4, 8), rf(4, 8)),
    p(r(22, -32, 'palm', -8)), p(r(21, -12))),
  theatre('035', '小惊讶', 'surprised', 1400,
    p(l(8, 9, 'fist'), rf(4, 6)), p(...pair(-30, -16, 'palm', -8), lf(-11, 20), rf(11, 20)),
    p(...pair(-21, -11, 'palm', -5), lf(-8, 14), rf(8, 14)), p(r(18, -3), lf(-7, 12))),
  G_036,
  theatre('037', '轻叹', 'sad', 1550,
    p(r(-7, 0, 'fist')), p(...pair(-16, -4, 'palm')),
    p(...pair(-5, 25, 'palm', 6), lf(-4, 9), rf(4, 9)), p(l(-5, 18), rf(5, 10))),
  theatre('038', '害羞', 'shy', 1600,
    p(r(-12, 0), lf(3, 9)), p(...pair(36, -26, 'palm', 14), lf(6, 9), rf(-6, 9)),
    p(l(45, -26, 'palm', 16), r(-40, -22, 'palm', -14), lf(8, 11), rf(-5, 8)), p(l(26, -8, 'pinch'))),
  theatre('039', '鼓劲', 'excited', 1450,
    p(l(4, 12, 'fist'), lf(-6, 5)), p(l(-10, 16, 'fist', 8)),
    p(l(-30, -33, 'fist', -10), r(16, 6, 'fist'), lf(-9, 16), rf(8, 12)), p(l(-17, -7, 'fist'), rf(7, 10))),
  theatre('040', '松一口气', 'relieved', 1500,
    p(r(-7, -3, 'fist')), p(...pair(18, -15, 'fist', 8)),
    p(...pair(-24, 12, 'palm', -4), lf(-6, 10), rf(6, 10)), p(l(-16, 14), r(12, 11))),
  theatre('041', '单脚点地', 'content', 1400,
    p(lf(4, 9), r(9, 6)), ...beat(p(lf(-6, 2), l(-12, 4)), p(lf(-11, 19), l(-16, -2))), p(lf(-7, 7))),
  theatre('042', '换重心', 'sly', 1500,
    p(rf(5, 4), l(-17, 4)), ...beat(p(lf(-7, 5), rf(15, 20), l(-20, -4), r(12, 8)), p(lf(-15, 20), rf(7, 5), l(-12, 8), r(20, -4))), p(lf(-10, 12), r(12, 2))),
  theatre('043', '踮脚', 'curious', 1500,
    p(lf(-3, 7), rf(3, 8)), p(lf(-5, 26), rf(5, 26), ...pair(-20, -10, 'palm')),
    p(lf(-9, 23), rf(9, 23), ...pair(-16, -6, 'palm')), p(rf(7, 14), l(-12, 2))),
  theatre('044', '原地踏步', 'happy', 1550,
    p(lf(-4, 6), r(9, -2)), ...beat(p(lf(-9, 3), rf(8, 19), l(-18, -6, 'fist'), r(12, 8, 'fist')), p(lf(-8, 19), rf(9, 3), l(-12, 8, 'fist'), r(18, -6, 'fist'))), p(rf(10, 10), l(-9, 6))),
  G_045,
  theatre('046', '左右侧滑', 'excited', 1550,
    p(lf(3, 8), l(7, 4)), ...beat(p(lf(-22, 15), rf(-6, 11), l(-28, -6, 'palm'), r(14, 4)), p(lf(6, 11), rf(22, 15), l(-14, 4), r(28, -6, 'palm'))), p(rf(12, 14), r(13, 2))),
  theatre('047', '站定急停', 'surprised', 1400,
    p(r(11, -2), lf(-6, 8)), p(lf(-22, 16), rf(9, 12), ...pair(-29, -10, 'palm', -8)),
    p(lf(-14, 15), rf(5, 14), ...pair(-20, -4, 'palm')), p(lf(-12, 12), rf(8, 12))),
  theatre('048', '单脚平衡', 'focused', 1600,
    p(rf(8, 7), l(-15, 4)), p(lf(-6, 24), rf(21, 3), ...pair(-35, -5, 'palm', -6)),
    p(lf(-4, 23), rf(25, 6), l(-31, -9, 'palm'), r(36, -1, 'palm')), p(rf(14, 9), l(-18, -1))),
  theatre('049', '踢腿', 'sly', 1450,
    p(rf(-6, 14), r(-3, 4)), p(rf(1, 8), l(-12, 4)),
    p(rf(32, 4), l(-22, -8, 'palm'), r(18, -4, 'fist')), p(rf(15, 13), l(-11, 2))),
  theatre('050', '弯腰捡东西', 'focused', 1600,
    p(l(-6, 9, 'pinch'), lf(-8, 6)), p(lf(-13, 12), rf(13, 12), l(-15, 38, 'pinch', 12)),
    p(l(-23, -8, 'pinch', -6), lf(-7, 10), rf(7, 10)), p(l(-9, 1, 'fist'), rf(5, 11))),
  G_051,
  theatre('052', '献花束', 'happy', 1900,
    p(l(11, 10, 'pinch'), r(-6, 4)), p(...pair(26, 3, 'palm')),
    withProp('bouquet', 'left', 17, ...pair(44, -11, 'palm', 12), lf(-7, 12)),
    withProp('bouquet', 'left', 23, ...pair(46, -21, 'palm', 14), rf(7, 12)), p(l(27, -6), r(-22, -3))),
  theatre('053', '捧出小爱心', 'love', 1850,
    p(l(14, 8, 'fist'), r(-12, 8, 'fist')), p(...pair(44, -6, 'palm', 10)),
    withProp('heart', 'left', 16, ...pair(41, -11, 'palm', 12), lf(-6, 11)),
    withProp('heart', 'left', 22, ...pair(41, -15, 'palm', 13), rf(6, 11)), p(l(26, 1, 'pinch'))),
  G_054,
  theatre('055', '拆礼盒', 'surprised', 1850,
    p(r(-15, 5, 'pinch')), withProp('gift', 'left', 9, l(41, 0, 'palm', 10), r(-30, 4, 'pinch')),
    withProp('gift', 'left', 11, l(41, -4, 'palm', 10), r(-44, -27, 'pinch', -10)),
    withProp('star', 'left', 26, l(41, -4, 'palm', 10), r(-38, -25, 'palm'), lf(-8, 14), rf(8, 14)), p(l(26, 1), r(-18, -5))),
  theatre('056', '送便笺', 'content', 1600,
    p(l(7, 9, 'pinch')), withProp('note', 'left', 13, l(16, -4, 'pinch', 8)),
    withProp('note', 'left', 15, l(-39, -12, 'pinch', -8), lf(-7, 12)), p(l(-18, -2, 'palm'))),
  theatre('057', '拉小旗', 'excited', 1650,
    p(r(-7, 7, 'pinch')), withProp('flag', 'left', 10, ...pair(41, -6, 'fist', 10)),
    withProp('flag', 'left', 19, ...pair(21, -18, 'fist', 6), lf(-8, 14), rf(8, 14)),
    withProp('flag', 'left', 12, ...pair(36, -10, 'fist', 8)), p(l(17, 0, 'fist'), r(-12, 4))),
  theatre('058', '撑小伞', 'content', 1750,
    p(l(-5, 12, 'fist')), withProp('umbrella', 'left', 6, l(-19, 2, 'fist')),
    withProp('umbrella', 'left', 20, l(-25, -28, 'fist', -8), lf(-7, 12)),
    withProp('umbrella', 'left', 18, l(-22, -23, 'fist', -6), rf(8, 12)), p(l(-14, -10, 'fist'), rf(6, 9))),
  G_059,
  theatre('060', '变魔术帽', 'sly', 1900,
    p(l(5, 10, 'fist'), r(-9, 2, 'pinch')), withProp('hat', 'left', 8, l(-16, 5, 'fist')),
    withProp('hat', 'left', 16, l(-28, -9, 'fist', -6), r(20, -14, 'point')),
    withProp('star', 'left', 28, l(-26, -13, 'palm', -6), r(24, -20, 'palm'), lf(-7, 13)), p(r(16, -6), lf(-5, 8))),
  G_061,
  theatre('062', '接到请求', 'focused', 1550,
    p(l(-14, 1), r(8, -3)), withProp('note', 'left', 30, l(-29, -8, 'palm')),
    withProp('note', 'left', 10, l(-24, -2, 'pinch'), lf(-6, 11)),
    withProp('note', 'left', 11, l(18, 2, 'fist', 8)), p(l(8, 7, 'pinch'))),
  G_063,
  theatre('064', '请稍候', 'content', 1450,
    p(l(4, 9, 'fist')), p(l(-18, -16, 'palm', -6)), p(l(-22, -25, 'palm', -8), lf(-5, 10)), p(l(-16, -8, 'palm'))),
  theatre('065', '指向结果', 'focused', 1450,
    p(r(4, 10, 'fist')), p(r(16, -5, 'point')), p(r(35, -6, 'point', -6), rf(8, 13)), p(r(22, 2, 'point'))),
  theatre('066', '需要补充', 'confused', 1500,
    p(r(7, 11), l(-7, 9)), p(...pair(-24, 4, 'palm', -6)),
    p(l(-27, -13, 'palm', -8), r(22, 3, 'palm', 6), lf(-6, 11)), p(l(-15, -5, 'pinch'))),
  theatre('067', '暂时卡住', 'worried', 1550,
    p(l(-10, 12, 'fist'), rf(6, 8)), withProp('block', 'left', 8, l(-27, -4, 'palm', -8)),
    withProp('block', 'left', 6, l(-17, 2, 'fist', -4), rf(9, 12)),
    withProp('block', 'left', 8, l(-25, -3, 'palm', -8), lf(-7, 11)), p(l(-14, 3), r(10, 0))),
  theatre('068', '重试', 'focused', 1550,
    p(r(8, 7, 'pinch')), p(r(16, -23, 'point', -6)), p(r(31, -11, 'point', -4)),
    p(r(16, 2, 'point', 4)), p(r(5, -13, 'point', 6)), p(r(14, -12, 'point'))),
  theatre('069', '主动停止', 'focused', 1400,
    p(l(5, 10, 'fist'), r(-5, 8, 'fist')), p(...pair(-20, -19, 'palm', -8)),
    p(...pair(-19, 6, 'palm', -4), lf(-6, 10), rf(6, 10)), p(l(-12, 4), r(9, 4))),
  theatre('070', '汇报结束', 'relieved', 1600,
    p(l(14, 7), r(-11, 3, 'pinch')), withProp('book', 'left', 12, l(39, -9, 'palm', 10), r(-38, -5, 'palm', -10)),
    withProp('book', 'left', 9, l(33, 4, 'fist', 8), r(-27, 8, 'fist', -8)), p(r(-13, 8, 'fist'))),
  G_071,
  theatre('072', '打哈欠', 'sleepy', 1650,
    p(l(7, 8, 'fist')), p(l(26, -22, 'palm', 14), r(-16, 14, 'palm'), lf(-5, 12)),
    p(l(37, -20, 'fist', 16), r(-20, 18, 'palm'), rf(6, 12)), p(l(18, -8, 'palm'))),
  theatre('073', '困了点头', 'sleep', 1650,
    p(lf(-4, 7), r(5, 14)), p(...pair(-6, 19, 'palm'), lf(-8, 9), rf(8, 9)),
    p(...pair(-10, 11, 'palm'), lf(-5, 7), rf(5, 7)), p(rf(7, 11), l(-7, 9))),
  theatre('074', '擦擦手', 'content', 1500,
    p(l(19, 8), r(-11, 6)), ...beat(p(l(45, -8, 'palm', 12), r(-39, -6, 'palm', -10)), p(l(38, -5, 'palm', 10), r(-46, -9, 'palm', -12))), p(l(24, 0, 'fist'), r(-18, 3))),
  theatre('075', '理理衣角', 'content', 1550,
    p(l(6, 1, 'pinch')), p(l(14, -12, 'pinch', 8)), p(l(17, 12, 'pinch', 10), lf(-5, 9)),
    p(l(13, 27, 'pinch', 12), rf(5, 9)), p(l(8, 14))),
  theatre('076', '擦玻璃', 'focused', 1650,
    p(l(7, 8, 'fist')), withProp('cloth', 'left', 4, l(17, -34, 'palm', 12)),
    withProp('cloth', 'left', 4, l(37, -22, 'palm', 14), rf(6, 11)),
    withProp('cloth', 'left', 4, l(20, -9, 'palm', 10), lf(-6, 11)), p(l(9, -11, 'pinch'))),
  theatre('077', '喝一口水', 'content', 1750,
    p(l(-6, 12, 'pinch')), withProp('cup', 'left', 9, l(-13, 1, 'fist')),
    withProp('cup', 'left', 13, l(29, -24, 'fist', 14), lf(-5, 9)),
    withProp('cup', 'left', 10, l(25, -20, 'fist', 12), rf(5, 9)), p(l(-9, 5, 'palm'))),
  theatre('078', '翻书待机', 'focused', 1800,
    p(l(13, 9), r(-12, 7)), withProp('book', 'left', 14, l(37, 1, 'palm', 10), r(-33, 4, 'palm', -10)),
    withProp('book', 'left', 16, l(37, -2, 'palm', 10), r(-38, -19, 'pinch', -10)), p(r(-16, 3, 'pinch'))),
  theatre('079', '晃下脚', 'content', 1500,
    p(rf(-1, 8), lf(-5, 7)), ...beat(p(lf(-19, 14), rf(8, 11), l(-10, 4)), p(lf(-8, 11), rf(19, 14), r(10, 4))), p(lf(-10, 12))),
  theatre('080', '安静抱膝', 'content', 1650,
    p(lf(2, 7), rf(-2, 8)), p(lf(6, 7), rf(-6, 7)),
    p(l(27, 24, 'palm', 12), r(-27, 24, 'palm', -12), lf(7, 5), rf(-7, 5)), p(l(17, 12), r(-13, 9))),
  theatre('081', '轻打拍子', 'content', 1450,
    p(l(-9, 4, 'fist')), ...beat(p(l(-23, -15, 'point', -6), lf(-8, 14)), p(l(-22, 4, 'point', -2), rf(8, 14))), p(lf(-6, 9), l(-14, -3, 'point'))),
  theatre('082', '指挥', 'focused', 1550,
    p(l(3, 7, 'pinch'), r(9, 5)), p(l(-27, -26, 'point', -8), r(16, -6, 'palm'), lf(-7, 12)),
    p(l(-8, -6, 'point'), r(24, -18, 'palm'), rf(7, 12)),
    p(l(-30, -6, 'point', -6), r(20, -10, 'palm')), p(r(14, -3), l(-15, -9, 'point'))),
  theatre('083', '摇摆', 'happy', 1550,
    p(rf(5, 6), r(9, 3)), ...beat(p(l(-24, -12, 'palm', -6), r(12, 10), lf(-12, 14)), p(l(-12, 10), r(24, -12, 'palm', 6), rf(12, 14))), p(lf(-8, 12), l(-14, 3))),
  theatre('084', '拍膝', 'happy', 1500,
    p(l(9, 14), rf(5, 6)), ...beat(p(l(20, 27, 'palm', 10), r(-12, 9), lf(-6, 12)), p(l(12, 10), r(-20, 27, 'palm', -10), rf(6, 12))), p(r(-9, 14), lf(-6, 10))),
  G_085,
  theatre('086', '敲鼓', 'happy', 1550,
    p(r(-12, -4, 'point'), l(13, 8)), ...beat(withProp('drum', 'left', 4, l(37, 10, 'point', 8), r(-36, -18, 'point', -8), lf(-7, 13)), withProp('drum', 'left', 4, l(37, -2, 'point', 8), r(-40, 9, 'point', -8), rf(7, 13))), p(r(-19, -4, 'point'), lf(-6, 10))),
  theatre('087', '举麦跟唱', 'joy', 1650,
    p(l(12, 7, 'fist'), rf(7, 5)), withProp('mic', 'left', 14, l(29, -16, 'fist', 12), r(20, -4, 'palm'), lf(-8, 14)),
    withProp('mic', 'left', 15, l(33, -18, 'fist', 14), r(28, -22, 'fist', 8), rf(8, 14)), p(r(15, 0), l(15, -4, 'fist'))),
  G_088,
  theatre('089', '踩四拍', 'focused', 1550,
    p(lf(-4, 3), r(11, 7)), ...beat(p(lf(-15, 21), rf(4, 5), l(-18, -6, 'fist')), p(lf(-4, 5), rf(15, 21), r(18, -6, 'fist'))), p(rf(7, 12), l(-8, 2))),
  theatre('090', '结束谢幕', 'happy', 1600,
    p(l(-8, 7), r(14, 2)), p(...pair(-30, -16, 'palm', -8), lf(-8, 14), rf(8, 14)),
    p(...pair(16, 15, 'palm', 8), lf(8, 5), rf(-8, 5)), p(l(8, 11), rf(5, 9))),
  G_091,
  G_092,
  G_093,
  G_094,
  theatre('095', '双手合十', 'content', 1600,
    p(l(13, 5), r(-9, 8)), p(...pair(34, -2, 'palm', 10)),
    p(...pair(47, -17, 'palm', 14), lf(-4, 9), rf(4, 9)), p(l(28, -4), r(-24, -3))),
  theatre('096', '雪花落掌', 'curious', 1850,
    p(l(-11, 2), r(10, -6, 'point')), withProp('snow', 'left', 34, l(-26, -8, 'palm', -6)),
    withProp('snow', 'left', 14, l(-29, -13, 'palm', -8), lf(-6, 11)), p(l(-17, -2, 'pinch'))),
  theatre('097', '灯笼点亮', 'content', 1800,
    p(l(1, 9, 'pinch')), withProp('lantern', 'left', -8, l(-14, -4, 'fist')),
    withProp('lantern', 'left', -7, l(-28, -29, 'fist', -8), lf(-7, 12)),
    withProp('lantern', 'left', -9, l(-24, -22, 'fist', -6), rf(7, 12)), p(l(-16, -8, 'fist'))),
  theatre('098', '举月亮', 'love', 1850,
    p(l(12, 9), r(-10, 8)), withProp('moon', 'left', 12, ...pair(38, -2, 'palm', 10)),
    withProp('moon', 'left', 22, ...pair(46, -27, 'palm', 14), lf(-7, 13), rf(7, 13)), p(l(28, -5), r(-22, 0))),
  theatre('099', '护小苗', 'focused', 1850,
    p(r(-12, 3, 'pinch'), l(15, 7)), withProp('sprout', 'left', 13, l(40, 6, 'palm', 10), r(-32, -12, 'palm', -8)),
    withProp('sprout', 'left', 20, l(39, 3, 'palm', 10), r(-44, -20, 'pinch', -10)), p(r(-17, -4), l(23, 5))),
  theatre('100', '收纳道具', 'content', 1700,
    p(r(-9, -2, 'pinch'), l(11, 10)), withProp('box', 'left', 10, l(39, 5, 'palm', 10), r(-24, -15, 'pinch', -8)),
    withProp('box', 'left', 10, l(39, 5, 'palm', 10), r(-43, -1, 'pinch', -10)), p(l(26, 7, 'fist'), r(-18, 6, 'fist'))),
]

export const compactGestures: readonly IslandGesture[] = [
  GL1_01,
  GL1_02,
  GL1_03,
  GL1_04,
  theatre('L1-05', '脚够地板', 'curious', 1550,
    p(lf(3, 6), r(7, 4)), p(lf(-6, 16)), p(lf(-9, 29), l(-12, 4, 'palm')), p(lf(-6, 19)), p(lf(-6, 11), r(10, 1))),
  GL1_06,
  GL1_07,
  GL1_08,
  theatre('L1-09', '小高跷换脚', 'joy', 1550,
    p(lf(-4, 9), rf(5, 5)), ...beat(p(lf(-9, 25), rf(12, 4), l(-10, -3, 'fist')), p(lf(-12, 4), rf(9, 25), r(10, -3, 'fist'))), p(lf(-6, 10), rf(6, 10))),
  theatre('L1-10', '整理袖口', 'focused', 1550,
    p(r(-7, 5, 'pinch')), ...beat(p(l(31, 10, 'fist', 8), r(-38, 9, 'pinch', -8)), p(l(21, 8, 'fist', 6), r(-26, 7, 'pinch', -6))), p(l(12, 6), r(-9, 9))),
  GL1_11,
  theatre('L1-12', '悄悄挥手', 'sly', 1550,
    p(r(2, 9, 'pinch'), lf(-4, 5)), p(r(18, -6, 'palm', -6)),
    p(r(29, 3, 'palm', -4), lf(-7, 9)), p(r(17, -4, 'palm', -6), rf(6, 9)), p(r(9, 3, 'palm'))),
]

const G_DRAG_1 = showpiece(
  'D01', '拎起来晃脚', 'surprised', 720,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 680, sustain: true },
  [
    pose([...pair(-18, -14, 'palm', -6), lf(-5, 6), rf(5, 6)], { ease: 'snap', weight: 0.7, eyes: 'surprised' }),
    pose([l(-22, -18, 'palm', -8), r(18, -12, 'palm', 6), lf(-8, 9), rf(4, 4)], { ease: 'sine', weight: 1, eyes: 'curious' }),
    pose([l(-18, -12, 'palm', -6), r(22, -18, 'palm', 8), lf(-4, 4), rf(8, 9)], { ease: 'sine', weight: 1, eyes: 'curious' }),
    pose([lf(-4, 5), rf(4, 5)], { ease: 'smooth', weight: 0.8, eyes: 'content' }),
  ],
)

const G_DRAG_2 = showpiece(
  'D02', '抓稳边缘', 'focused', 720,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 760, sustain: true },
  [
    pose([...pair(10, -6, 'fist', 8), lf(-4, 5), rf(4, 5)], { ease: 'snap', weight: 0.7, eyes: 'focused' }),
    pose([l(14, -16, 'fist', 10), r(-14, -16, 'fist', -10), lf(-7, 7), rf(7, 7)], { ease: 'sine', weight: 1, eyes: 'focused' }),
    pose([l(12, -14, 'fist', 9), r(-12, -14, 'fist', -9), lf(-5, 5), rf(5, 5)], { ease: 'sine', weight: 1, eyes: 'curious' }),
    pose([lf(-4, 5), rf(4, 5)], { ease: 'smooth', weight: 0.8, eyes: 'content' }),
  ],
)

const G_DRAG_3 = showpiece(
  'D03', '好奇张望', 'curious', 760,
  { startIndex: 1, endIndex: 2, cycles: 3, cycleMs: 820, sustain: true },
  [
    pose([l(-14, -10, 'palm'), r(14, -10, 'palm')], { ease: 'sine', weight: 0.7, eyes: 'curious' }),
    pose([l(-20, -14, 'palm', -6), r(12, 2, 'fist'), lf(-7, 7)], { ease: 'sine', weight: 1, eyes: 'curious' }),
    pose([l(-12, 2, 'fist'), r(20, -14, 'palm', 6), rf(7, 7)], { ease: 'sine', weight: 1, eyes: 'curious' }),
    pose([lf(-4, 5), rf(4, 5)], { ease: 'smooth', weight: 0.8, eyes: 'content' }),
  ],
)

export const dragGestures: readonly IslandGesture[] = [G_DRAG_1, G_DRAG_2, G_DRAG_3]

export const L3_IDLE_POOL = ['071', '072', '073', '074', '075', '076', '077', '078', '079', '080'] as const
export const L3_DRAGGING_POOL = ['D01', 'D02', 'D03'] as const
export const L3_LISTENING_POOL = ['011', '012', '022', '062'] as const
export const L3_PROCESSING_POOL = ['021', '024', '028', '029'] as const

export const L3_SPEAKING_POOLS: Record<IslandEmotion, readonly string[]> = {
  neutral: ['013', '015', '016', '019', '020'],
  happy: ['031', '032', '033', '088', '094'],
  concerned: ['036', '037', '040', '066', '067'],
  curious: ['004', '017', '025', '027', '030'],
  calm: ['009', '014', '041', '091', '095'],
}

export const gestureById = new Map([...islandGestures, ...compactGestures, ...dragGestures].map(action => [action.id, action]))

const REQUEST_ALIASES = new Map<string, string>([
  ['挥挥手', '001'],
  ['打个招呼', '001'],
  ['打招呼', '001'],
  ['招招手', '001'],
  ['比心', '005'],
  ['比个心', '005'],
  ['发射爱心', '005'],
  ['求抱抱', '007'],
  ['抱一下', '007'],
  ['挥手再见', '008'],
  ['说再见', '008'],
  ['鞠个躬', '009'],
  ['击个掌', '010'],
  ['庆祝', '031'],
  ['庆祝一下', '031'],
  ['欢呼', '031'],
  ['鼓个掌', '032'],
  ['点赞', '033'],
  ['竖大拇指', '033'],
  ['敬个礼', '034'],
  ['道个歉', '036'],
  ['跳一下', '045'],
  ['蹦一下', '045'],
  ['献花', '051'],
  ['送朵花', '051'],
  ['送花', '051'],
  ['变朵花', '051'],
  ['变出一朵花', '051'],
  ['抛星星', '054'],
  ['接星星', '054'],
  ['吹个泡泡', '059'],
  ['打勾', '061'],
  ['伸懒腰', '071'],
  ['伸个懒腰', '071'],
  ['喝口水', '077'],
  ['弹吉他', '085'],
  ['舞一段', '088'],
  ['跳个舞', '088'],
  ['跳舞', '088'],
  ['送杯咖啡', '091'],
  ['递咖啡', '091'],
  ['喝咖啡', '091'],
  ['过生日', '092'],
  ['吹蜡烛', '092'],
  ['撒花', '093'],
  ['放礼花', '093'],
  ['比个耶', '094'],
  ['剪刀手', '094'],
])

export function requestedGesture(text: string) {
  const request = text
    .trim()
    .replace(/[。！!？?～~]+$/, '')
    .replace(/^(?:请|帮我|给我|你|能不能|可以|来)+/, '')
    .replace(/(?:给我看|一下|吧|一个|一朵|一段)+$/, '')
    .trim()
  const alias = REQUEST_ALIASES.get(request)
  return alias ? gestureById.get(alias) : islandGestures.find(action => request === action.name || request === '表演' + action.name)
}

export const islandGestureRequest = 'ai00-island-gesture'
