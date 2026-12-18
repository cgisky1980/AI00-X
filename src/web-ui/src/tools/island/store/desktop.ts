import { invoke, isTauri } from '@tauri-apps/api/core'
import { WindowAPI, type AppWindowId } from '@/infrastructure/windows/WindowAPI'
import { intentLabels, type IntentGuess } from './concierge'

export interface LaunchTarget {
  id: string
  label: string
  kind: 'exe' | 'shortcut' | 'uri' | 'defaultBrowser' | 'appWindow'
  path?: string
  processName?: string
  windowId?: string
  source: string
  usageSecs?: number
}

export interface LaunchReceipt {
  requestId: string
  status: string
  message: string
  target: LaunchTarget
  pid?: number
  elapsedMs: number
}

export interface AliasEntry {
  phrase: string
  target: LaunchTarget
  createdAt: number
  updatedAt: number
  scope: string
}

export interface LearningEvent {
  kind: string
  query: string
  target?: string
  candidates?: string[]
  message?: string
  count: number
  at: number
}

export const learningLabels: Record<string, string> = {
  notFound: '没找到',
  ambiguous: '有歧义',
  correction: '已记住',
  launchFailed: '启动失败',
}

export type IslandRoute =
  | {
      kind: 'launch'
      requestId: string
      target: LaunchTarget
      candidates: LaunchTarget[]
      decision: string
      latencyMs: number
    }
  | {
      kind: 'ambiguous'
      requestId: string
      query: string
      candidates: LaunchTarget[]
      latencyMs: number
    }
  | { kind: 'aliasSaved'; phrase: string; target: LaunchTarget; message: string }
  | { kind: 'notFound'; requestId: string; query: string; message: string }
  | { kind: 'notLaunch'; reason: string; message: string }
  | { kind: 'uiTask'; requestId: string; text: string; message: string; launch?: LaunchTarget }
  | { kind: 'uiStop'; message: string }
  | { kind: 'none' }

/** 模型判定 launch 后，把应用名/叫法交给本机程序目录解析（不再跑语言词面规则）。 */
export async function resolveIslandLaunch(query: string): Promise<IslandRoute | undefined> {
  if (!isTauri() || !query.trim()) return undefined
  try {
    return await invoke<IslandRoute>('island_route_input', { request: { text: query.trim() } })
  } catch (error) {
    console.warn('[island] local launch resolve failed', error)
    return undefined
  }
}

export async function launchLocalTarget(target: LaunchTarget): Promise<LaunchReceipt> {
  if (target.kind === 'appWindow' && target.windowId) {
    await WindowAPI.open(target.windowId as AppWindowId)
    return {
      requestId: crypto.randomUUID(),
      status: 'launched',
      message: `已打开「${target.label}」。`,
      target,
      elapsedMs: 0,
    }
  }
  return invoke<LaunchReceipt>('island_launch_target', {
    request: { requestId: crypto.randomUUID(), target },
  })
}

export async function listAliases(): Promise<AliasEntry[]> {
  if (!isTauri()) return []
  return invoke<AliasEntry[]>('island_list_aliases')
}

export async function rememberAlias(phrase: string, target: LaunchTarget): Promise<AliasEntry> {
  return invoke<AliasEntry>('island_set_alias', { request: { phrase, target } })
}

export async function forgetAlias(phrase: string): Promise<boolean> {
  return invoke<boolean>('island_delete_alias', { phrase })
}

export async function listLearningEvents(): Promise<LearningEvent[]> {
  if (!isTauri()) return []
  return invoke<LearningEvent[]>('island_list_learning_events')
}

export async function clearLearningEvents(): Promise<void> {
  if (!isTauri()) return
  return invoke('island_clear_learning_events')
}

/** 本地路由命中的意图条展示（来源标记为 local，便于核对没有调用 LLM）。 */
export function localIntent(route: IslandRoute): IntentGuess {
  const latencyMs = route.kind === 'launch' || route.kind === 'ambiguous' ? route.latencyMs : undefined
  const confidence = route.kind === 'ambiguous' ? 0.5 : route.kind === 'notLaunch' ? 1 : 1
  return {
    kind: 'desktop',
    label: intentLabels.desktop,
    confidence,
    probabilities: { [intentLabels.desktop]: confidence },
    source: 'local',
    latencyMs,
  }
}
