import { useId, useLayoutEffect, useRef, useState } from 'react'
import { AudioLines, Check, BookOpen, Box, Cake, Clipboard, CloudMoon, Coffee, Circle, Drum, Flower, Flower2, Flag, Gift, Guitar, Heart, Lamp, Mic, Search, Shirt, Snowflake, Sparkles, Sprout, Square, Star, Umbrella, WandSparkles } from 'lucide-react'
import type { EyeExpression } from './activities/IslandEyes'
import type { IslandGesture, Limb, Pose, Prop } from '../store/islandGestures'

const props = {
  flower: Flower2, bouquet: Flower, heart: Heart, star: Star, note: Clipboard, lens: Search, gift: Gift,
  flag: Flag, umbrella: Umbrella, hat: WandSparkles, check: Check, block: Square, clock: AudioLines, bubble: Circle,
  cloth: Shirt, cup: Coffee, book: BookOpen, guitar: Guitar, drum: Drum, mic: Mic, cake: Cake,
  confetti: Sparkles, snow: Snowflake, lantern: Lamp, moon: CloudMoon, sprout: Sprout, box: Box,
} satisfies Partial<Record<Prop, typeof Star>>

const limbs: Limb[] = ['left', 'right', 'leftFoot', 'rightFoot']
const rest: Pose = { limbs: [] }
const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(max, n))
const mix = (a: number, b: number, t: number) => a + (b - a) * t

export function IslandGestureLayer({ action, level, reduced, paused = false, time }: {
  action: IslandGesture; level: number; reduced: boolean; paused?: boolean; time?: number
}) {
  const id = useId()
  const svg = useRef<SVGSVGElement>(null)
  const [geometry, setGeometry] = useState({ width: 0, height: 0, radius: 0, x: 0, y: 0, eyeCutout: '' })
  const [elapsed, setElapsed] = useState(0)
  const clock = useRef(0)
  useLayoutEffect(() => {
    const element = svg.current
    const body = element?.parentElement?.querySelector('.dynamic-island, .island-gesture-preview__body')
      ?? element?.parentElement?.closest('.dynamic-island, .island-gesture-preview__body')
    if (!body) return
    function measure() {
      if (!body) return
      const bounds = body.getBoundingClientRect()
      const radius = Number.parseFloat(getComputedStyle(body).borderTopLeftRadius) || 0
      const eyes = Array.from(body.querySelectorAll('.island-eyes')).map(eye => eye.getBoundingClientRect()).find(rect => rect.width && rect.height)
      const eyeCutout = eyes ? `M${eyes.left - bounds.left} ${eyes.top - bounds.top}h${eyes.width}v${eyes.height}h-${eyes.width}Z` : ''
      setGeometry({ width: bounds.width, height: bounds.height, radius, x: bounds.x, y: bounds.y, eyeCutout })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(body)
    window.addEventListener('resize', measure)
    return () => { observer.disconnect(); window.removeEventListener('resize', measure) }
  }, [])

  useLayoutEffect(() => {
    if (reduced || paused || time !== undefined) return
    const begin = performance.now() - clock.current
    let frame: number
    const tick = (now: number) => {
      clock.current = Math.min(action.duration, now - begin)
      setElapsed(clock.current)
      if (clock.current < action.duration) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [action.duration, paused, reduced, time])

  const { width, height, radius, x, y } = geometry
  if (width === 0) return <svg ref={svg} className="island-gesture" aria-hidden="true" />
  const storyboard = [rest, ...action.frames, rest]
  // Hold the fullest prop reveal (or the middle pose) long enough to read it.
  let peak = Math.floor(action.frames.length / 2)
  let highest = -Infinity
  action.frames.forEach((frame, i) => {
    if (frame.prop && (frame.lift ?? 0) > highest) { peak = i; highest = frame.lift ?? 0 }
  })
  const hold = highest === -Infinity ? 400 : 800
  const movingTime = action.duration - hold
  const peakAt = movingTime * (peak + 1) / (storyboard.length - 1)
  const playhead = time === undefined ? elapsed : clamp(time, 0, action.duration)
  const motionClock = playhead - clamp(playhead - peakAt, 0, hold)
  const position = motionClock / movingTime * (storyboard.length - 1)
  const index = Math.min(storyboard.length - 2, Math.floor(position))
  const fraction = position - index
  const ease = fraction * fraction * (3 - 2 * fraction)
  const staticPose = action.frames[peak]
  const before = reduced ? staticPose : storyboard[index]
  const after = reduced ? staticPose : storyboard[index + 1]

  function layout(limb: Limb) {
    const left = limb === 'left' || limb === 'leftFoot'
    const foot = limb.endsWith('Foot')
    const direction = left ? 1 : -1
    const inset = level === 1 ? 8 : 1
    const rootX = foot && level !== 1 ? width * (left ? .32 : .68) : left ? inset : width - inset
    const rootY = foot ? height - (level === 1 ? 8 : 1) : level === 1 ? 8 : height * .48 - 2
    function resolve(pose: Pose) {
      const reach = pose.limbs.find(item => item[0] === limb)
      const restX = level === 1 ? 5 : foot ? 4 : 13
      const restY = level === 1 ? (foot ? 6 : -6) : 15
      const lengthScale = level === 3 ? 1.08 : 1
      const dx = (reach ? reach[1] : -direction * restX) * lengthScale
      const dy = (reach?.[2] ?? restY) * lengthScale
      const inward = dx * direction
      const extended = !foot && inward > 24 ? mix(inward, width / 2 - 6, clamp((inward - 24) / 21, 0, 1)) * direction : dx
      return { x: rootX + extended, y: rootY + dy, bend: reach?.[4] ?? 0 }
    }
    const a = resolve(before)
    const b = resolve(after)
    const endX = clamp(mix(a.x, b.x, ease), 7 - x, innerWidth - x - 7)
    const endY = clamp(mix(a.y, b.y, ease), 7 - y, innerHeight - y - 7)
    const bend = mix(a.bend, b.bend, ease)
    return {
      x: endX, y: endY,
      path: `M${rootX} ${rootY} Q${mix(rootX, endX, .4) - bend} ${mix(rootY, endY, .42) + bend} ${endX} ${endY}`,
    }
  }
  const segments = Object.fromEntries(limbs.map(limb => [limb, layout(limb)])) as Record<Limb, ReturnType<typeof layout>>
  function propAnchor(pose: Pose) {
    const hand = segments[pose.hand ?? 'left']
    return { x: hand.x, y: hand.y - (pose.lift ?? 0) }
  }
  const from = propAnchor(before.prop ? before : after)
  const to = propAnchor(after.prop ? after : before)
  const prop = ease < .5 ? before.prop ?? after.prop : after.prop ?? before.prop
  const Icon = prop && props[prop]
  const propOpacity = before.prop && after.prop ? 1 : before.prop ? 1 - ease : after.prop ? ease : 0
  const phase = reduced ? peak + 1 : position
  let expression: EyeExpression = action.eyes
  const sleepy = action.eyes === 'sleep' || action.eyes === 'sleepy'
  if (phase < 1.5) expression = sleepy ? 'sleepy' : highest !== -Infinity ? 'focused' : 'curious'
  else if (phase > storyboard.length - 2.5) {
    if (sleepy) expression = 'sleepy'
    else if (['happy', 'love', 'joy', 'excited'].includes(action.eyes)) expression = 'happy'
    else if (['worried', 'guilty', 'sad'].includes(action.eyes)) expression = 'sad'
    else expression = 'content'
  } else if (action.id === '051' && prop) expression = phase <= peak + 1 ? 'surprised' : 'love'
  const pose = ease < .5 ? before : after
  const lead = pose.limbs[0]?.[0]
  const focus = prop ? { x: mix(from.x, to.x, ease), y: mix(from.y, to.y, ease) } : lead ? segments[lead] : { x: width / 2, y: height / 2 }
  return (
    <svg ref={svg} className="island-gesture" data-eye-expression={expression}
      data-gaze-x={clamp((focus.x - width / 2) / (width / 2), -1, 1)}
      data-gaze-y={clamp((focus.y - height / 2) / (height / 2), -.65, .65)} data-gesture={action.id} data-level={level} aria-hidden="true">
      <defs>
        <clipPath id={id + '-face'}><path clipRule="evenodd" d={`M-256 -256H${width + 256}V${height + 256}H-256Z ${geometry.eyeCutout}`} /></clipPath>
        <clipPath id={id}><rect x={8} y={8} width={Math.max(0, width - 16)} height={Math.max(0, height - 16)} rx={Math.max(0, Math.min(radius, height / 2) - 8)} /></clipPath>
        <g id={id + '-limbs'}>
          {limbs.map(limb => <path key={limb} className="island-gesture__arm" d={segments[limb].path} />)}
        </g>
      </defs>
      <g clipPath={`url(#${id}-face)`}>
      <use href={'#' + id + '-limbs'} />
      <use href={'#' + id + '-limbs'} className="island-gesture__inside" clipPath={`url(#${id})`} />
      {Icon && <g opacity={propOpacity} transform={`translate(${clamp(mix(from.x, to.x, ease), 15 - x, innerWidth - x - 15)} ${clamp(mix(from.y, to.y, ease), 15 - y, innerHeight - y - 15)}) scale(${.65 + .35 * propOpacity})`}>
        <Icon data-prop={prop} className="island-gesture__prop" x={-14} y={-14} size={28} />
      </g>}
      </g>
    </svg>
  )
}
