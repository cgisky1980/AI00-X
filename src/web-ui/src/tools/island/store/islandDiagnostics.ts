/**
 * 灵动岛最近意图环形记录（localStorage 键 ai00-x:island-diagnostics）。
 *
 * 只记录来源/标签/置信度/延迟/时间，不保存隐私原文；设置 → 灵动岛 → 诊断只读展示。
 */
export interface IslandIntentDiagnostic {
  source: string
  label: string
  confidence: number
  latencyMs?: number
  at: number
}

const KEY = 'ai00-x:island-diagnostics'
const LIMIT = 20

export function readIslandDiagnostics(): IslandIntentDiagnostic[] {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || '[]') as unknown
    if (!Array.isArray(raw)) return []
    return raw
      .filter((item): item is IslandIntentDiagnostic => (
        !!item
        && typeof item === 'object'
        && typeof (item as IslandIntentDiagnostic).label === 'string'
        && Number.isFinite((item as IslandIntentDiagnostic).at)
      ))
      .slice(-LIMIT)
  } catch {
    return []
  }
}

export function recordIslandIntent(entry: Omit<IslandIntentDiagnostic, 'at'> & { at?: number }): void {
  try {
    const next = [...readIslandDiagnostics(), { ...entry, at: entry.at ?? Date.now() }].slice(-LIMIT)
    localStorage.setItem(KEY, JSON.stringify(next))
  } catch {
    // 诊断记录失败不阻断语音分发。
  }
}

export function clearIslandDiagnostics(): void {
  try {
    localStorage.removeItem(KEY)
  } catch {
    // ignore
  }
}
