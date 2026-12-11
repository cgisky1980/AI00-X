/**
 * 灵动岛每轮上下文注入日志（localStorage 环形，最多 20 条）。
 *
 * 只记录各层字符数、命中的记忆 id 和截断层，不保存对话原文；
 * 设置 → 灵动岛 → 诊断里只读展示，用来回答「这轮模型到底看到了什么」。
 */
export interface IslandContextLogEntry {
  at: number
  topicId?: string
  budget: number
  total: number
  p0: number
  p1: number
  p2: number
  p3: number
  memories: string[]
  truncated: string[]
}

const KEY = 'ai00-x:island-context-log'
const LIMIT = 20

export function readContextLog(): IslandContextLogEntry[] {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || '[]') as unknown
    if (!Array.isArray(raw)) return []
    return raw.filter((item): item is IslandContextLogEntry => (
      !!item && typeof item === 'object'
      && Number.isFinite((item as IslandContextLogEntry).at)
      && Number.isFinite((item as IslandContextLogEntry).total)
    )).slice(-LIMIT)
  } catch {
    return []
  }
}

export function recordContextBuild(entry: Omit<IslandContextLogEntry, 'at'> & { at?: number }): void {
  try {
    const next = [...readContextLog(), { ...entry, at: entry.at ?? Date.now() }].slice(-LIMIT)
    localStorage.setItem(KEY, JSON.stringify(next))
  } catch {
    // 记录失败不阻断回答。
  }
}

export function clearContextLog(): void {
  try {
    localStorage.removeItem(KEY)
  } catch {
    // ignore
  }
}
