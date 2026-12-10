import { useEffect, useState } from 'react'
import chatStateRules from './chatStateRules.json'

/**
 * 灵动岛助手人设（localStorage 键 ai00-x:island-persona）。
 *
 * 人设只影响岛上普通对话、话题上下文与动作回执；提问朗读忠实原题。
 * 设置页与岛侧共享同一份配置，同窗自定义事件 + 跨窗 storage 事件同步。
 */

export type IslandPersonaKind = 'chat' | 'question' | 'progress' | 'action'

export interface IslandPersonaTemplates {
  chat: string
  question: string
  progress: string
  action: string
}

export interface IslandPersonaConfig {
  name: string
  address: string
  tone: string
  detail: string
  customPersona: string
  speak: boolean
  speaker: string
  templates: IslandPersonaTemplates
}

export const DEFAULT_ISLAND_PERSONA: IslandPersonaConfig = {
  name: '灵',
  address: '你',
  tone: '简洁',
  detail: '简短',
  customPersona: '',
  speak: true,
  speaker: 'Serena',
  templates: {
    chat: chatStateRules.defaultTemplate,
    question: '忠实原题朗读，不改写、不扩写选项。',
    progress: '只引用真实任务状态，不编造未发生的步骤。',
    action: '简短回执，保持原回执语义。',
  },
}

const KEY = 'ai00-x:island-persona'
const EVENT = 'ai00-x:island-persona-changed'

function normalize(raw: unknown): IslandPersonaConfig {
  if (!raw || typeof raw !== 'object') return { ...DEFAULT_ISLAND_PERSONA, templates: { ...DEFAULT_ISLAND_PERSONA.templates } }
  const value = raw as Partial<IslandPersonaConfig>
  return {
    ...DEFAULT_ISLAND_PERSONA,
    ...value,
    templates: { ...DEFAULT_ISLAND_PERSONA.templates, ...(value.templates ?? {}) },
  }
}

export function getIslandPersona(): IslandPersonaConfig {
  try {
    return normalize(JSON.parse(localStorage.getItem(KEY) || 'null'))
  } catch {
    return normalize(null)
  }
}

export function saveIslandPersona(persona: IslandPersonaConfig): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(persona))
  } catch {
    // localStorage 不可用时保留内存态；下次读取回默认值。
  }
  window.dispatchEvent(new Event(EVENT))
}

export function resetIslandPersona(): void {
  try {
    localStorage.removeItem(KEY)
  } catch {
    // ignore
  }
  window.dispatchEvent(new Event(EVENT))
}

export function useIslandPersona(): IslandPersonaConfig {
  const [persona, setPersona] = useState(getIslandPersona)
  useEffect(() => {
    const sync = () => setPersona(getIslandPersona())
    window.addEventListener('storage', sync)
    window.addEventListener(EVENT, sync)
    return () => {
      window.removeEventListener('storage', sync)
      window.removeEventListener(EVENT, sync)
    }
  }, [])
  return persona
}

const TEMPLATE_LABELS: Record<IslandPersonaKind, string> = {
  chat: '普通回答',
  question: '提问朗读',
  progress: '进展',
  action: '动作回执',
}

/** 生成 system prompt 片段：人设 + 对应场景模板。 */
export function buildPersonaPrompt(persona: IslandPersonaConfig, kind: IslandPersonaKind): string {
  const lines = [
    `你是灵动岛助手「${persona.name || DEFAULT_ISLAND_PERSONA.name}」，称呼用户为「${persona.address || DEFAULT_ISLAND_PERSONA.address}」。`,
    `语气：${persona.tone || DEFAULT_ISLAND_PERSONA.tone}；回答详略：${persona.detail || DEFAULT_ISLAND_PERSONA.detail}。`,
  ]
  if (persona.customPersona.trim()) lines.push(`人设补充：${persona.customPersona.trim()}`)
  // 当前场景模板优先，其余三类一并给出，避免跨场景调用丢规则。
  const order: IslandPersonaKind[] = [
    kind,
    ...(['chat', 'question', 'progress', 'action'] as IslandPersonaKind[]).filter(item => item !== kind),
  ]
  for (const item of order) {
    const template = persona.templates[item]?.trim()
    if (template) lines.push(`${TEMPLATE_LABELS[item]}：${template}`)
  }
  return lines.join('\n')
}
