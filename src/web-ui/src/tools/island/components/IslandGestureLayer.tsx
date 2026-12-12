import { useId, useLayoutEffect, useRef, useState } from 'react'
import {
  AudioLines,
  BookOpen,
  Box,
  Cake,
  Check,
  Circle,
  Clipboard,
  CloudMoon,
  Coffee,
  Drum,
  Flag,
  Flower,
  Flower2,
  Gift,
  Guitar,
  Heart,
  Lamp,
  Mic,
  Search,
  Shirt,
  Snowflake,
  Sparkles,
  Sprout,
  Square,
  Star,
  Umbrella,
  WandSparkles,
} from 'lucide-react'
import type { IslandGesture, Limb, Prop } from '../store/islandGestures'
import {
  getTimelineTiming,
  sampleGestureTimeline,
  type PropFxKind,
  type PropSprite,
} from '../store/islandGestureTimeline'
import { computeLimbGeometry, type ComputedLimbGeometry } from '../store/islandLimbGeometry'

const PROP_ICONS = {
  flower: Flower2,
  bouquet: Flower,
  heart: Heart,
  star: Star,
  note: Clipboard,
  lens: Search,
  gift: Gift,
  flag: Flag,
  umbrella: Umbrella,
  hat: WandSparkles,
  check: Check,
  block: Square,
  clock: AudioLines,
  bubble: Circle,
  cloth: Shirt,
  cup: Coffee,
  book: BookOpen,
  guitar: Guitar,
  drum: Drum,
  mic: Mic,
  cake: Cake,
  confetti: Sparkles,
  snow: Snowflake,
  lantern: Lamp,
  moon: CloudMoon,
  sprout: Sprout,
  box: Box,
} satisfies Record<Prop, typeof Star>

const ALL_LIMBS: readonly Limb[] = ['left', 'right', 'leftFoot', 'rightFoot']
const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(max, n))
const fmt = (n: number) => Number(n.toFixed(2))

export interface IslandGestureLayerProps {
  action: IslandGesture
  level: number
  reduced: boolean
  paused?: boolean
  time?: number
  sustain?: boolean
  releasing?: boolean
  releaseAtMs?: number
  suppressBodyMotion?: boolean
  onComplete?: () => void
}

function renderPropFx(fx: PropFxKind | undefined, playheadMs: number) {
  if (!fx || fx === 'spin') return null
  const wave = (playheadMs / 480) * Math.PI * 2
  const cycle = (playheadMs % 900) / 900

  switch (fx) {
    case 'sparkle': {
      const s1 = 0.65 + 0.35 * Math.sin(wave)
      const s2 = 0.65 + 0.35 * Math.sin(wave + 2.1)
      const s3 = 0.65 + 0.35 * Math.sin(wave + 4.2)
      return (
        <g className="island-gesture__fx island-gesture__fx--sparkle">
          <path d="M0 -4 L1.2 -1.2 L4 0 L1.2 1.2 L0 4 L-1.2 1.2 L-4 0 L-1.2 -1.2 Z" transform={`translate(-16 -13) scale(${fmt(s1)})`} />
          <path d="M0 -3.5 L1 -1 L3.5 0 L1 1 L0 3.5 L-1 1 L-3.5 0 L-1 -1 Z" transform={`translate(16 -10) scale(${fmt(s2)})`} />
          <path d="M0 -3 L0.9 -0.9 L3 0 L0.9 0.9 L0 3 L-0.9 0.9 L-3 0 L-0.9 -0.9 Z" transform={`translate(2 -19) scale(${fmt(s3)})`} />
        </g>
      )
    }
    case 'steam': {
      const rise = fmt(-cycle * 8)
      const fade = fmt(Math.sin(cycle * Math.PI) * 0.85)
      return (
        <g className="island-gesture__fx island-gesture__fx--steam" opacity={fade} transform={`translate(0 ${rise})`}>
          <path d="M-4 -14 Q-7 -19 -3 -23 Q0 -26 -3 -30" />
          <path d="M4 -13 Q1 -18 5 -22 Q8 -25 4 -29" />
        </g>
      )
    }
    case 'float': {
      const driftY = fmt(-cycle * 10)
      const driftX = fmt(Math.sin(wave) * 3)
      return (
        <g className="island-gesture__fx island-gesture__fx--float" opacity={fmt(0.45 + 0.45 * Math.sin(cycle * Math.PI))}>
          <circle cx={fmt(14 + Number(driftX))} cy={fmt(-10 + Number(driftY))} r={3.2} />
          <circle cx={fmt(-13 - Number(driftX) * 0.6)} cy={fmt(-14 + Number(driftY) * 0.7)} r={2.1} />
        </g>
      )
    }
    case 'notes': {
      const bob1 = fmt(Math.sin(wave) * 3.5)
      const bob2 = fmt(Math.cos(wave) * 3.5)
      return (
        <g className="island-gesture__fx island-gesture__fx--notes">
          <g transform={`translate(-17 ${fmt(-12 + Number(bob1))})`}>
            <circle cx={0} cy={3} r={2} />
            <path d="M1.8 3 V-4 L6 -2.5" />
          </g>
          <g transform={`translate(16 ${fmt(-14 + Number(bob2))})`}>
            <circle cx={0} cy={3} r={2} />
            <path d="M1.8 3 V-4 L6 -5" />
          </g>
        </g>
      )
    }
    case 'confetti': {
      const spread = 0.75 + cycle * 0.55
      const fade = fmt(1 - cycle * 0.55)
      return (
        <g className="island-gesture__fx island-gesture__fx--confetti" opacity={fade} transform={`scale(${fmt(spread)})`}>
          <rect x={-18} y={-14} width={3.6} height={2.2} rx={1} transform="rotate(-24 -18 -14)" />
          <circle cx={17} cy={-12} r={2} />
          <rect x={-13} y={11} width={3.4} height={2.2} rx={1} transform="rotate(32 -13 11)" />
          <circle cx={14} cy={12} r={1.8} />
        </g>
      )
    }
    case 'pulse': {
      const ringR = fmt(13 + cycle * 9)
      const alpha = fmt((1 - cycle) * 0.72)
      return (
        <g className="island-gesture__fx island-gesture__fx--pulse" opacity={alpha}>
          <circle cx={0} cy={0} r={ringR} />
        </g>
      )
    }
  }
}

export function IslandGestureLayer({
  action,
  level,
  reduced,
  paused = false,
  time,
  sustain = false,
  releasing = false,
  releaseAtMs,
  suppressBodyMotion = false,
  onComplete,
}: IslandGestureLayerProps) {
  const id = useId()
  const svg = useRef<SVGSVGElement>(null)
  const [geometry, setGeometry] = useState({ width: 0, height: 0, radius: 0, x: 0, y: 0, eyeCutout: '' })
  const [elapsed, setElapsed] = useState(0)
  const clock = useRef(0)
  const internalReleaseAt = useRef<number | undefined>(undefined)
  const completedRef = useRef(false)
  const onCompleteRef = useRef(onComplete)
  onCompleteRef.current = onComplete

  const timing = getTimelineTiming(action)
  const effectiveSustain = Boolean(sustain && action.tailLoop?.sustain)

  // Reset internal clock on action switch when uncontrolled
  useLayoutEffect(() => {
    if (time !== undefined) return
    clock.current = 0
    internalReleaseAt.current = undefined
    completedRef.current = false
    setElapsed(0)
  }, [action.id, time])

  // Capture exact playhead timestamp when sustained state enters graceful release
  useLayoutEffect(() => {
    if (time !== undefined) return
    if (releasing) {
      if (internalReleaseAt.current === undefined) {
        internalReleaseAt.current = clock.current
      }
    } else if (effectiveSustain) {
      internalReleaseAt.current = undefined
      completedRef.current = false
    }
  }, [releasing, effectiveSustain, time])

  useLayoutEffect(() => {
    const element = svg.current
    const body = element?.parentElement?.querySelector('.dynamic-island, .island-gesture-preview__body')
      ?? element?.parentElement?.closest('.dynamic-island, .island-gesture-preview__body')
    if (!body) return
    function measure() {
      if (!body) return
      const el = body as HTMLElement
      const bounds = el.getBoundingClientRect()
      // Use untransformed layout dimensions so tilt/squash on .island-character never inflates rootX/rootY away from the body
      const w = el.offsetWidth || bounds.width
      const h = el.offsetHeight || bounds.height
      const radius = Number.parseFloat(getComputedStyle(el).borderTopLeftRadius) || 0
      const eyes = Array.from(el.querySelectorAll('.island-eyes')).map(eye => eye.getBoundingClientRect()).find(rect => rect.width && rect.height)
      const scaleX = w > 0 && bounds.width > 0 ? bounds.width / w : 1
      const scaleY = h > 0 && bounds.height > 0 ? bounds.height / h : 1
      const eyeCutout = eyes
        ? `M${fmt((eyes.left - bounds.left) / scaleX)} ${fmt((eyes.top - bounds.top) / scaleY)}h${fmt(eyes.width / scaleX)}v${fmt(eyes.height / scaleY)}h-${fmt(eyes.width / scaleX)}Z`
        : ''
      setGeometry({ width: w, height: h, radius, x: bounds.x, y: bounds.y, eyeCutout })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(body)
    window.addEventListener('resize', measure)
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [])

  useLayoutEffect(() => {
    if (reduced || paused || time !== undefined) return
    const begin = performance.now() - clock.current
    let frame = 0
    const tick = (now: number) => {
      const raw = Math.max(0, now - begin)
      const activeReleaseAt = internalReleaseAt.current
      const endMs = activeReleaseAt !== undefined
        ? activeReleaseAt + timing.outroMs
        : effectiveSustain
          ? undefined
          : timing.totalMs

      if (endMs !== undefined && raw >= endMs) {
        clock.current = endMs
        setElapsed(endMs)
        if (!completedRef.current) {
          completedRef.current = true
          onCompleteRef.current?.()
        }
        return
      }

      clock.current = raw
      setElapsed(raw)
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [effectiveSustain, paused, reduced, releasing, time, timing.outroMs, timing.totalMs])

  const activeReleaseAt = time !== undefined ? releaseAtMs : internalReleaseAt.current
  const playhead = Math.max(0, time ?? elapsed)
  const sampled = sampleGestureTimeline(action, playhead, {
    level,
    reduced,
    sustain: effectiveSustain,
    releaseAtMs: activeReleaseAt,
  })

  // Synchronize whole-body micro-physics onto .island-character / .island-gesture-preview__stage
  useLayoutEffect(() => {
    const stage = svg.current?.closest<HTMLElement>('.island-character, .island-gesture-preview__stage')
    if (!stage) return

    const clearBodyVars = () => {
      delete stage.dataset.charAnimating
      stage.style.removeProperty('--island-char-x')
      stage.style.removeProperty('--island-char-y')
      stage.style.removeProperty('--island-char-tilt')
      stage.style.removeProperty('--island-char-sx')
      stage.style.removeProperty('--island-char-sy')
    }

    if (reduced || suppressBodyMotion || sampled.phase === 'done') {
      clearBodyVars()
      return clearBodyVars
    }

    const { sway, lift, tilt, squash } = sampled.body
    const hasDisplacement =
      Math.abs(sway) > 0.02 || Math.abs(lift) > 0.02 || Math.abs(tilt) > 0.02 || Math.abs(squash) > 0.001

    if (!hasDisplacement) {
      clearBodyVars()
      return clearBodyVars
    }

    const sx = 1 - squash * 0.85
    const sy = 1 + squash
    stage.dataset.charAnimating = 'true'
    stage.style.setProperty('--island-char-x', `${fmt(sway)}px`)
    stage.style.setProperty('--island-char-y', `${fmt(lift)}px`)
    stage.style.setProperty('--island-char-tilt', `${fmt(tilt)}deg`)
    stage.style.setProperty('--island-char-sx', sx.toFixed(3))
    stage.style.setProperty('--island-char-sy', sy.toFixed(3))
  }, [
    reduced,
    sampled.body,
    sampled.phase,
    suppressBodyMotion,
  ])

  // Ensure body variables are cleaned up cleanly on unmount
  useLayoutEffect(() => {
    const element = svg.current
    return () => {
      const stage = element?.closest<HTMLElement>('.island-character, .island-gesture-preview__stage')
      if (!stage) return
      delete stage.dataset.charAnimating
      stage.style.removeProperty('--island-char-x')
      stage.style.removeProperty('--island-char-y')
      stage.style.removeProperty('--island-char-tilt')
      stage.style.removeProperty('--island-char-sx')
      stage.style.removeProperty('--island-char-sy')
    }
  }, [])

  const { width, height, radius, x, y } = geometry
  if (width === 0) return <svg ref={svg} className="island-gesture" aria-hidden="true" />

  const viewportWidth = typeof window !== 'undefined' ? window.innerWidth : 0
  const viewportHeight = typeof window !== 'undefined' ? window.innerHeight : 0
  const bounds = {
    islandWidth: width,
    islandHeight: height,
    islandX: x,
    islandY: y,
    viewportWidth,
    viewportHeight,
    level,
  }

  const limbGeoms = Object.fromEntries(
    ALL_LIMBS.map(limb => [limb, computeLimbGeometry(limb, sampled.limbs[limb], bounds)]),
  ) as Record<Limb, ComputedLimbGeometry>

  function resolveSpritePosition(sprite: PropSprite): { x: number; y: number } {
    const anchor = sprite.anchor ?? 'left'
    let baseX = width / 2
    let baseY = level === 1 ? height + 8 : height * 0.24
    if (anchor === 'left') {
      baseX = limbGeoms.left.endX
      baseY = limbGeoms.left.endY
    } else if (anchor === 'right') {
      baseX = limbGeoms.right.endX
      baseY = limbGeoms.right.endY
    } else if (anchor === 'free') {
      baseX = width / 2
      baseY = level === 1 ? height + 12 : height * 0.48
    }

    const rawX = baseX + (sprite.x ?? 0)
    const rawY = baseY + (sprite.y ?? 0)
    const minX = viewportWidth > 0 ? 16 - x : -256
    const maxX = viewportWidth > 0 ? viewportWidth - x - 16 : width + 256
    // Keep L1 props safely clear of the top screen edge
    const minY = level === 1
      ? Math.max(viewportHeight > 0 ? 16 - y : 2, 2)
      : viewportHeight > 0
        ? 16 - y
        : -256
    const maxY = viewportHeight > 0 ? viewportHeight - y - 16 : height + 256

    return {
      x: clamp(rawX, Math.min(minX, maxX), Math.max(minX, maxX)),
      y: clamp(rawY, Math.min(minY, maxY), Math.max(minY, maxY)),
    }
  }

  const focusPoint = sampled.gazeProp
    ? resolveSpritePosition(sampled.gazeProp)
    : sampled.leadLimb
      ? { x: limbGeoms[sampled.leadLimb].endX, y: limbGeoms[sampled.leadLimb].endY }
      : { x: width / 2, y: height / 2 }

  const gazeX = width > 0 ? clamp((focusPoint.x - width / 2) / (width / 2), -1, 1) : 0
  const gazeY = height > 0 ? clamp((focusPoint.y - height / 2) / (height / 2), -0.65, 0.65) : 0
  const hasBriefcase = sampled.props.some(sprite => sprite.kind === 'box')

  return (
    <svg
      ref={svg}
      className="island-gesture"
      data-eye-expression={sampled.eyes}
      data-gaze-x={fmt(gazeX)}
      data-gaze-y={fmt(gazeY)}
      data-gesture={action.id}
      data-phase={sampled.phase}
      data-level={level}
      data-briefcase-motion={hasBriefcase ? 'true' : undefined}
      aria-hidden="true"
    >
      <defs>
        <clipPath id={id + '-face'}>
          <path clipRule="evenodd" d={`M-512 -512H${width + 512}V${height + 512}H-512Z ${geometry.eyeCutout}`} />
        </clipPath>
        <clipPath id={id}>
          <rect
            x={8}
            y={8}
            width={Math.max(0, width - 16)}
            height={Math.max(0, height - 16)}
            rx={Math.max(0, Math.min(radius, height / 2) - 8)}
          />
        </clipPath>
        <g id={id + '-limbs'}>
          {ALL_LIMBS.map(limb => {
            if (sampled.limbs[limb].activity <= 0.04) return null
            const geom = limbGeoms[limb]
            const isFoot = limb.endsWith('Foot')
            return (
              <g key={limb}>
                <path className="island-gesture__arm" d={geom.armPath} />
                {geom.padCircle && (
                  <circle
                    className={isFoot ? 'island-gesture__foot-pad' : 'island-gesture__hand-pad'}
                    cx={geom.padCircle.cx}
                    cy={geom.padCircle.cy}
                    r={geom.padCircle.r}
                  />
                )}
                {geom.terminalStrokePaths.map((strokeD, idx) => (
                  <path
                    key={idx}
                    className={isFoot ? 'island-gesture__foot' : 'island-gesture__hand-finger'}
                    d={strokeD}
                  />
                ))}
              </g>
            )
          })}
        </g>
      </defs>
      <g clipPath={`url(#${id}-face)`}>
        <use href={'#' + id + '-limbs'} />
        <use href={'#' + id + '-limbs'} className="island-gesture__inside" clipPath={`url(#${id})`} />
        {sampled.props.map((sprite, index) => {
          const Icon = PROP_ICONS[sprite.kind]
          const opacity = clamp(sprite.opacity ?? 1, 0, 1)
          if (!Icon || opacity <= 0.01) return null
          const pos = resolveSpritePosition(sprite)
          const spinDeg = !reduced && sprite.fx === 'spin' ? playhead * 0.16 : 0
          const rot = fmt((sprite.rotate ?? 0) + spinDeg)
          const sc = fmt(Math.max(0.1, sprite.scale ?? 1))
          return (
            <g
              key={`${sprite.kind}-${sprite.anchor ?? 'left'}-${index}`}
              opacity={fmt(opacity)}
              transform={`translate(${fmt(pos.x)} ${fmt(pos.y)}) rotate(${rot}) scale(${sc})`}
            >
              {!reduced && renderPropFx(sprite.fx, playhead)}
              <Icon data-prop={sprite.kind} className="island-gesture__prop" x={-14} y={-14} size={28} />
            </g>
          )
        })}
      </g>
    </svg>
  )
}
