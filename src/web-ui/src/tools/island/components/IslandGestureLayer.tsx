import { useId, useLayoutEffect, useRef, useState } from 'react'
import { AudioLines, Check, BookOpen, Box, Cake, Clipboard, CloudMoon, Coffee, Circle, Drum, Flower, Flower2, Flag, Gift, Guitar, Heart, Lamp, Mic, Search, Shirt, Snowflake, Sparkles, Sprout, Square, Star, Umbrella, WandSparkles } from 'lucide-react'
import type { Hand, IslandGesture, Limb, Pose, Prop } from '../store/islandGestures'

const props = {
  flower: Flower2, bouquet: Flower, heart: Heart, star: Star, note: Clipboard, lens: Search, gift: Gift,
  flag: Flag, umbrella: Umbrella, hat: WandSparkles, check: Check, block: Square, clock: AudioLines, bubble: Circle,
  cloth: Shirt, cup: Coffee, book: BookOpen, guitar: Guitar, drum: Drum, mic: Mic, cake: Cake,
  confetti: Sparkles, snow: Snowflake, lantern: Lamp, moon: CloudMoon, sprout: Sprout, box: Box,
} satisfies Partial<Record<Prop, typeof Star>>

const hands: Record<Hand, string> = {
  palm: 'M-4 3Q-6 0-5-2L-4-5Q-3-6-2-4L-2-7Q-1-8 0-6L1-7Q3-8 3-5L4-5Q6-5 5-2L4 2Q2 6-2 5Z',
  fist: 'M-5 1L-5-2Q-5-5-2-5H3Q6-4 6-1L5 3Q4 6 0 5L-3 4Z',
  point: 'M-4 4L-5 0Q-5-2-2-2H-1V-9Q1-11 2-8V-3Q6-3 5 2L4 5Z',
  pinch: 'M-4 4Q-7 1-5-3L-1-6Q1-7 3-5L5-2L3 0L1-2L-1-1L3 1L4 4Z',
  peace: 'M-4 4L-5 0L-4-8Q-3-10-1-8L0-3L2-8Q4-10 5-8L3-2Q7-1 5 3L4 5Z',
  thumb: 'M-5 3V-2L-2-4L-1-9Q2-11 3-8L2-4H5Q8-3 6 1L4 5H-4Z',
}

const limbs: Limb[] = ['left', 'right', 'leftFoot', 'rightFoot']
const rest: Pose = { limbs: [] }
const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(max, n))
const mix = (a: number, b: number, t: number) => a + (b - a) * t

export function IslandGestureLayer({ action, level, reduced, paused = false, carryingBriefcase = false }: {
  action: IslandGesture; level: number; reduced: boolean; paused?: boolean; carryingBriefcase?: boolean
}) {
  const id = useId()
  const svg = useRef<SVGSVGElement>(null)
  const [geometry, setGeometry] = useState({ width: 0, height: 0, radius: 0, x: 0, y: 0 })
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
      setGeometry({ width: bounds.width, height: bounds.height, radius, x: bounds.x, y: bounds.y })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(body)
    window.addEventListener('resize', measure)
    return () => { observer.disconnect(); window.removeEventListener('resize', measure) }
  }, [])

  useLayoutEffect(() => {
    if (reduced || paused) return
    const begin = performance.now() - clock.current
    let frame: number
    const tick = (now: number) => {
      clock.current = Math.min(action.duration, now - begin)
      setElapsed(clock.current)
      if (clock.current < action.duration) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [action.duration, paused, reduced])

  const { width, height, radius, x, y } = geometry
  if (width === 0) return <svg ref={svg} className="island-gesture" aria-hidden="true" />
  const storyboard = [rest, ...action.frames, rest]
  const position = elapsed / action.duration * (storyboard.length - 1)
  const index = Math.min(storyboard.length - 2, Math.floor(position))
  const fraction = position - index
  const ease = fraction * fraction * (3 - 2 * fraction)
  const staticPose = action.frames.find(frame => frame.prop) ?? action.frames[Math.floor(action.frames.length / 2)]
  const before = reduced ? staticPose : storyboard[index]
  const after = reduced ? staticPose : storyboard[index + 1]
  const mirrorToLeft = carryingBriefcase && !action.frames.some(frame => frame.limbs.some(reach => reach[0] === 'left'))

  function layout(limb: Limb) {
    const left = limb === 'left' || limb === 'leftFoot'
    const foot = limb.endsWith('Foot')
    const direction = left ? 1 : -1
    const inset = level === 1 ? Math.min(radius * .18, 8) : 3
    const rootX = foot ? width * (left ? .32 : .68) : left ? inset : width - inset
    const rootY = foot ? height - 3 : height * (level === 1 ? .30 : .35)
    function resolve(pose: Pose) {
      const mirrored = mirrorToLeft && limb === 'left'
      const reach = pose.limbs.find(item => item[0] === (mirrored ? 'right' : limb))
      const dx = reach ? reach[1] * (mirrored ? -1 : 1) : foot ? -direction * 5 : -direction * 12
      const dy = reach?.[2] ?? (foot ? 12 : 11)
      const inward = dx * direction
      const extended = !foot && inward > 24 ? mix(inward, width / 2 - 6, clamp((inward - 24) / 21, 0, 1)) * direction : dx
      return { x: rootX + extended, y: rootY + dy, bend: (reach?.[4] ?? 0) * (mirrored ? -1 : 1), hand: reach?.[3] }
    }
    const a = resolve(before)
    const b = resolve(after)
    const endX = clamp(mix(a.x, b.x, ease), 7 - x, innerWidth - x - 7)
    const endY = clamp(mix(a.y, b.y, ease), 7 - y, innerHeight - y - 7)
    const bend = mix(a.bend, b.bend, ease)
    return {
      x: endX, y: endY, foot, hand: (ease < .5 ? a.hand ?? b.hand : b.hand ?? a.hand),
      angle: Math.atan2(endX - rootX, rootY - endY) * 180 / Math.PI,
      path: `M${rootX} ${rootY} Q${mix(rootX, endX, .4) - bend} ${mix(rootY, endY, .42) + bend} ${endX} ${endY}`,
    }
  }
  const segments = Object.fromEntries(limbs.map(limb => [limb, layout(limb)])) as Record<Limb, ReturnType<typeof layout>>
  function propAnchor(pose: Pose) {
    const hand = segments[carryingBriefcase ? 'left' : pose.hand ?? 'left']
    return { x: hand.x, y: hand.y - (pose.lift ?? 0) }
  }
  const from = propAnchor(before.prop ? before : after)
  const to = propAnchor(after.prop ? after : before)
  const prop = ease < .5 ? before.prop ?? after.prop : after.prop ?? before.prop
  const Icon = prop && props[prop]
  const propOpacity = before.prop && after.prop ? 1 : before.prop ? 1 - ease : after.prop ? ease : 0
  return (
    <svg ref={svg} className="island-gesture" data-gesture={action.id}
      data-briefcase-motion={carryingBriefcase && !reduced || undefined} aria-hidden="true">
      <defs>
        <clipPath id={id}><rect width={width} height={height} rx={Math.min(radius, height / 2)} /></clipPath>
        <g id={id + '-limbs'}>
          {limbs.map(limb => {
            if (limb === 'right' && carryingBriefcase) return null
            const part = segments[limb]
            return <g key={limb}>
              <path className="island-gesture__arm" d={part.path} />
              {part.hand && <path className="island-gesture__hand" d={hands[part.hand]} transform={`translate(${part.x} ${part.y}) rotate(${part.angle})`} />}
              {part.foot && <ellipse className="island-gesture__hand" cx={part.x} cy={part.y} rx="5" ry="3.5" />}
            </g>
          })}
        </g>
      </defs>
      <use href={'#' + id + '-limbs'} className="island-gesture__outline" clipPath={`url(#${id})`} />
      <use href={'#' + id + '-limbs'} />
      {carryingBriefcase && <svg x="100%" y="48%" width="1" height="1" overflow="visible">
        <path className="island-gesture__arm island-gesture__briefcase-arm" d="M-4 -2Q4 0 12 13" />
      </svg>}
      {Icon && <g opacity={propOpacity} transform={`translate(${clamp(mix(from.x, to.x, ease), 11 - x, innerWidth - x - 11)} ${clamp(mix(from.y, to.y, ease), 11 - y, innerHeight - y - 11)})`}>
        <Icon className="island-gesture__prop" x={-10} y={-10} size={20} />
      </g>}
    </svg>
  )
}
