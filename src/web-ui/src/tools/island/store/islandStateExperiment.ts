/**
 * 灵动岛分模式 state 实验设置（计划 §6.2）。
 *
 * 每模式独立 `off / shadow / enabled`：
 * - off：完全走现行零态路径；
 * - shadow：现行路径驱动界面，候选模式旁路运行并记录差异（只做回放/比较）；
 * - enabled：本地提出完整 Decision（严格校验失败或 kind 超出策略范围时回退一次）。
 *
 * 设置只存 localStorage，不写皮肤/主题；指纹仅用于诊断归档，实际生效指纹以
 * 引擎状态诊断（`rwkv_state_status`）为准。
 */
export type IslandStateMode = 'chat' | 'dispatch' | 'delegate' | 'clarify'
export type IslandStateArm = 'off' | 'shadow' | 'enabled'
export type IslandStateModes = Record<IslandStateMode, IslandStateArm>

export interface IslandStateExperiment {
  modes: IslandStateModes
  fingerprints: Partial<Record<IslandStateMode, string>>
  updatedAt: number
}

export const islandStateModes: IslandStateMode[] = ['chat', 'dispatch', 'delegate', 'clarify']

const KEY = 'ai00-x:island-state-experiment:v1'

const defaults: IslandStateModes = { chat: 'enabled', dispatch: 'enabled', delegate: 'off', clarify: 'off' }

const arms: IslandStateArm[] = ['off', 'shadow', 'enabled']

export function readIslandStateExperiment(): IslandStateExperiment {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || '{}') as Partial<IslandStateExperiment>
    const modes = { ...defaults }
    for (const mode of islandStateModes) {
      const arm = raw.modes?.[mode]
      if (arm && arms.includes(arm)) modes[mode] = arm
    }
    return {
      modes,
      fingerprints: raw.fingerprints && typeof raw.fingerprints === 'object' ? raw.fingerprints : {},
      updatedAt: Number.isFinite(raw.updatedAt) ? Number(raw.updatedAt) : 0,
    }
  } catch {
    return { modes: { ...defaults }, fingerprints: {}, updatedAt: 0 }
  }
}

export function writeIslandStateExperiment(next: Partial<IslandStateExperiment>): IslandStateExperiment {
  const current = readIslandStateExperiment()
  const modes: IslandStateModes = { ...current.modes }
  for (const mode of islandStateModes) {
    const arm = next.modes?.[mode]
    if (arm && arms.includes(arm)) modes[mode] = arm
  }
  const merged: IslandStateExperiment = {
    modes,
    fingerprints: { ...current.fingerprints, ...(next.fingerprints ?? {}) },
    updatedAt: Date.now(),
  }
  try {
    localStorage.setItem(KEY, JSON.stringify(merged))
  } catch {
    // 设置写入失败不阻断路由。
  }
  return merged
}

export function stateArm(mode: IslandStateMode): IslandStateArm {
  return readIslandStateExperiment().modes[mode]
}

export function setStateArm(mode: IslandStateMode, arm: IslandStateArm): IslandStateExperiment {
  const modes = { ...readIslandStateExperiment().modes, [mode]: arm }
  return writeIslandStateExperiment({ modes })
}

/** JEV hint → 候选模式。qa 不进入 dispatch（qa 由 chat 模式负责）。 */
export function dispatchStateModeForHint(hint?: string): IslandStateMode | undefined {
  switch (hint) {
    case 'delegate': return 'delegate'
    case 'clarify': return 'clarify'
    case 'search':
    case 'vision':
    case 'desktop':
    case 'navigate':
    case 'followup':
    case 'projects':
    case 'tasks':
      return 'dispatch'
    case 'qa':
      return undefined
    default:
      return 'dispatch'
  }
}

/** 模式允许输出的 Decision.kind 集合（dispatch 允许用 clarify 纠正边界歧义）。 */
export function allowedKindsForState(mode: IslandStateMode): string[] | undefined {
  switch (mode) {
    case 'dispatch': return ['search', 'vision', 'desktop', 'navigate', 'followup', 'projects', 'tasks', 'clarify']
    case 'delegate': return ['delegate']
    case 'clarify': return ['clarify']
    case 'chat': return ['qa']
    default: return undefined
  }
}
