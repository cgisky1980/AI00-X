import { create } from 'zustand'

export interface IslandScreenRect { left: number; top: number; width: number; height: number }
export interface IslandSummon {
  x: number
  y: number
  window?: { windowId: string; title: string; processName: string; processId?: number; rect: IslandScreenRect } | null
  files?: string[]
  folder?: string | null
  selection?: string | null
}

export interface IslandMaterial {
  id: string
  label: string
  window?: IslandSummon['window']
  files?: string[]
  folder?: string | null
  selection?: string | null
  image?: string
}

interface Materials {
  pending?: IslandMaterial
  entries: Record<string, IslandMaterial[]>
  stage: (material?: IslandMaterial) => void
  add: (topic: string, material: IslandMaterial) => void
  remove: (topic: string, id: string) => void
}

export const useIslandMaterials = create<Materials>(set => ({
  entries: {},
  stage: pending => set({ pending }),
  add: (topic, material) => set(s => ({
    entries: { ...s.entries, [topic]: [...(s.entries[topic] ?? []), material] },
  })),
  remove: (topic, id) => set(s => ({
    entries: { ...s.entries, [topic]: (s.entries[topic] ?? []).filter(item => item.id !== id) },
  })),
}))

export function summonMaterial(summon: IslandSummon): IslandMaterial | undefined {
  if (!summon.window) return
  const { window, files, folder, selection } = summon
  return { id: crypto.randomUUID(), label: window.title || window.processName, window, files, folder, selection }
}
