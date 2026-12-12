import type { Hand, Limb } from './islandGestures'
import type { SampledLimbState } from './islandGestureTimeline'

export interface LimbViewportBounds {
  islandWidth: number
  islandHeight: number
  islandX: number
  islandY: number
  viewportWidth: number
  viewportHeight: number
  level: number
}

export interface ComputedLimbGeometry {
  limb: Limb
  rootX: number
  rootY: number
  endX: number
  endY: number
  wristAngleDeg: number
  armPath: string
  /** 极简胶囊手型或脚掌附加笔触路径（与主干共享圆头描边风格，内外裁切层 100% 同步） */
  terminalStrokePaths: string[]
  /** 掌心/拳头饱满圆垫（可选填充圆） */
  padCircle?: { cx: number; cy: number; r: number }
}

const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(max, n))
const mix = (a: number, b: number, t: number) => a + (b - a) * t
const fmt = (n: number) => Number(n.toFixed(2))

function polarOffset(cx: number, cy: number, angleDeg: number, dist: number): [number, number] {
  const rad = (angleDeg * Math.PI) / 180
  return [cx + Math.cos(rad) * dist, cy + Math.sin(rad) * dist]
}

export function buildHandGeometry(
  hand: Hand,
  cx: number,
  cy: number,
  wristAngleDeg: number,
  isLeft: boolean,
  scale: number,
  activity: number,
): { strokePaths: string[]; padCircle?: { cx: number; cy: number; r: number } } {
  if (activity < 0.16) {
    return { strokePaths: [] }
  }
  const s = scale * (0.7 + 0.3 * clamp(activity, 0, 1))
  // Thumb side flips naturally for left vs right hand
  const thumbSign = isLeft ? -1 : 1
  const strokePaths: string[] = []

  switch (hand) {
    case 'palm': {
      // 圆润小掌垫 + 侧张小拇指芽 + 微展掌尖，挥手与摊掌一目了然
      const [tipX, tipY] = polarOffset(cx, cy, wristAngleDeg, 5.2 * s)
      const [thumbX, thumbY] = polarOffset(cx, cy, wristAngleDeg + thumbSign * 56, 6.8 * s)
      strokePaths.push(`M${fmt(cx)} ${fmt(cy)} L${fmt(tipX)} ${fmt(tipY)}`)
      strokePaths.push(`M${fmt(cx)} ${fmt(cy)} L${fmt(thumbX)} ${fmt(thumbY)}`)
      return {
        strokePaths,
        padCircle: { cx: fmt(cx), cy: fmt(cy), r: fmt(4.8 * s) },
      }
    }
    case 'fist': {
      // 饱满有力的小圆拳头（庆祝、碰拳、握杯）
      const [knuckleX, knuckleY] = polarOffset(cx, cy, wristAngleDeg, 2.2 * s)
      return {
        strokePaths,
        padCircle: { cx: fmt(knuckleX), cy: fmt(knuckleY), r: fmt(5.9 * s) },
      }
    }
    case 'point': {
      // 圆拳底座 + 沿手腕切线灵巧探出的食指
      const [fingerX, fingerY] = polarOffset(cx, cy, wristAngleDeg, 10.6 * s)
      strokePaths.push(`M${fmt(cx)} ${fmt(cy)} L${fmt(fingerX)} ${fmt(fingerY)}`)
      return {
        strokePaths,
        padCircle: { cx: fmt(cx), cy: fmt(cy), r: fmt(4.5 * s) },
      }
    }
    case 'peace': {
      // 圆头 V 字双指分叉（比耶、数第二点）
      const [f1x, f1y] = polarOffset(cx, cy, wristAngleDeg - 21, 10.2 * s)
      const [f2x, f2y] = polarOffset(cx, cy, wristAngleDeg + 21, 10.2 * s)
      strokePaths.push(`M${fmt(cx)} ${fmt(cy)} L${fmt(f1x)} ${fmt(f1y)}`)
      strokePaths.push(`M${fmt(cx)} ${fmt(cy)} L${fmt(f2x)} ${fmt(f2y)}`)
      return {
        strokePaths,
        padCircle: { cx: fmt(cx), cy: fmt(cy), r: fmt(4.3 * s) },
      }
    }
    case 'thumb': {
      // 饱满小拳 + 向上竖起的圆头大拇指（点赞）
      // Bias thumb upward on screen while respecting hand orientation
      const upAngle = -90 + clamp(((wristAngleDeg + 90) % 360) * 0.22, -28, 28)
      const [tx, ty] = polarOffset(cx, cy, upAngle, 10.2 * s)
      strokePaths.push(`M${fmt(cx)} ${fmt(cy)} L${fmt(tx)} ${fmt(ty)}`)
      return {
        strokePaths,
        padCircle: { cx: fmt(cx), cy: fmt(cy), r: fmt(5.1 * s) },
      }
    }
    case 'pinch': {
      // 拇指与食指呈精巧弧形捏合 / 半心弧（双手比心、指尖心、拈花、夹便笺）
      const [p1mX, p1mY] = polarOffset(cx, cy, wristAngleDeg - 28, 5.4 * s)
      const [p2mX, p2mY] = polarOffset(cx, cy, wristAngleDeg + 28, 5.4 * s)
      const [meetX, meetY] = polarOffset(cx, cy, wristAngleDeg, 8.6 * s)
      strokePaths.push(`M${fmt(cx)} ${fmt(cy)} Q${fmt(p1mX)} ${fmt(p1mY)} ${fmt(meetX)} ${fmt(meetY)}`)
      strokePaths.push(`M${fmt(cx)} ${fmt(cy)} Q${fmt(p2mX)} ${fmt(p2mY)} ${fmt(meetX)} ${fmt(meetY)}`)
      return {
        strokePaths,
        padCircle: { cx: fmt(cx), cy: fmt(cy), r: fmt(3.8 * s) },
      }
    }
  }
}

function buildFootGeometry(
  cx: number,
  cy: number,
  isLeft: boolean,
  scale: number,
  state: SampledLimbState,
): { strokePaths: string[]; padCircle?: { cx: number; cy: number; r: number } } {
  if (state.activity < 0.14) {
    return { strokePaths: [] }
  }
  const s = scale * (0.75 + 0.25 * clamp(state.activity, 0, 1))
  const outSign = isLeft ? -1 : 1
  // Toe perks up when tapping upward or swinging outward
  const toePitch = clamp((state.vy * 0.06) - (state.dy < 8 ? 14 : 0), -26, 22)
  const toeAngle = (outSign < 0 ? 180 : 0) - outSign * toePitch
  const [toeX, toeY] = polarOffset(cx, cy, toeAngle, 6.2 * s)
  return {
    strokePaths: [`M${fmt(cx)} ${fmt(cy)} L${fmt(toeX)} ${fmt(toeY)}`],
    padCircle: { cx: fmt(cx), cy: fmt(cy), r: fmt(4.1 * s) },
  }
}

export function computeLimbGeometry(
  limb: Limb,
  state: SampledLimbState,
  bounds: LimbViewportBounds,
): ComputedLimbGeometry {
  const { islandWidth: width, islandHeight: height, islandX: x, islandY: y, viewportWidth, viewportHeight, level } = bounds
  const isLeft = limb === 'left' || limb === 'leftFoot'
  const isFoot = limb.endsWith('Foot')
  const direction = isLeft ? 1 : -1

  const inset = level === 1 ? 8 : 4
  const rootX = isFoot && level !== 1 ? width * (isLeft ? 0.34 : 0.66) : isLeft ? inset : width - inset
  const rootY = isFoot ? height - (level === 1 ? 8 : 4) : level === 1 ? 8 : height * 0.48 - 2

  const lengthScale = level === 3 ? 1.08 : 1
  const rawDx = state.dx * lengthScale
  const rawDy = state.dy * lengthScale

  // Preserve cross-body reach scaling in L3 so symmetric pairs (e.g. dx=45) meet cleanly at island center
  const inward = rawDx * direction
  const extendedDx = !isFoot && level !== 1 && inward > 24
    ? mix(inward, Math.max(24, width / 2 - 6), clamp((inward - 24) / 21, 0, 1)) * direction
    : rawDx

  const minX = viewportWidth > 0 ? 8 - x : -512
  const maxX = viewportWidth > 0 ? viewportWidth - x - 8 : width + 512
  const minY = viewportHeight > 0 ? 8 - y : -512
  const maxY = viewportHeight > 0 ? viewportHeight - y - 8 : height + 512

  const endX = clamp(rootX + extendedDx, Math.min(minX, maxX), Math.max(minX, maxX))
  const endY = clamp(rootY + rawDy, Math.min(minY, maxY), Math.max(minY, maxY))

  const spanX = endX - rootX
  const spanY = endY - rootY
  const dist = Math.hypot(spanX, spanY)

  // Tangential velocity lag gives rubber-hose suppleness during fast waves, hops, and tosses
  const lagX = clamp(-state.vx * 0.016, -9, 9)
  const lagY = clamp(-state.vy * 0.016, -9, 9)

  // Normal vector for authored bend
  const nx = dist > 0.5 ? -spanY / dist : 0
  const ny = dist > 0.5 ? spanX / dist : 1
  const bendAmount = state.bend

  // Natural shoulder/hip launch tangent from shell silhouette
  const launchX = isFoot ? -direction * 1.5 : -direction * (level === 1 ? 3 : 6)
  const launchY = isFoot ? 4 : level === 1 ? -2 : 2

  const c1x = mix(rootX, endX, 0.34) + launchX + nx * bendAmount * 0.65 + lagX * 0.45
  const c1y = mix(rootY, endY, 0.34) + launchY + ny * bendAmount * 0.65 + lagY * 0.45
  const c2x = mix(rootX, endX, 0.72) + nx * bendAmount * 0.95 + lagX
  const c2y = mix(rootY, endY, 0.72) + ny * bendAmount * 0.95 + lagY

  const tangentDx = endX - c2x
  const tangentDy = endY - c2y
  const wristAngleDeg = Math.hypot(tangentDx, tangentDy) > 0.25
    ? (Math.atan2(tangentDy, tangentDx) * 180) / Math.PI
    : Math.hypot(spanX, spanY) > 0.25
      ? (Math.atan2(spanY, spanX) * 180) / Math.PI
      : isFoot
        ? 90
        : isLeft
          ? 180
          : 0

  const armPath = `M${fmt(rootX)} ${fmt(rootY)} C${fmt(c1x)} ${fmt(c1y)} ${fmt(c2x)} ${fmt(c2y)} ${fmt(endX)} ${fmt(endY)}`
  const handScale = level === 1 ? 0.82 : 1.02

  const terminal = isFoot
    ? buildFootGeometry(endX, endY, isLeft, handScale, state)
    : buildHandGeometry(state.hand, endX, endY, wristAngleDeg, isLeft, handScale, state.activity)

  return {
    limb,
    rootX: fmt(rootX),
    rootY: fmt(rootY),
    endX: fmt(endX),
    endY: fmt(endY),
    wristAngleDeg: fmt(wristAngleDeg),
    armPath,
    terminalStrokePaths: terminal.strokePaths,
    padCircle: terminal.padCircle,
  }
}
