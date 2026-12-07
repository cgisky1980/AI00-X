import { create } from 'zustand'

/** L1 收起 / L2 快览 / L3 语音对话。 */
export type IslandState = 'compact' | 'expanded' | 'voice'

// 音乐/音效弹层已升级为独立「乐」窗口（music-window），islandStore 仅剩
// 动态岛形态管理；原 popups 机制随 MusicPopup/SfxPopup 一并退役。
interface IslandStore {
  state: IslandState
  setState: (s: IslandState) => void
}

export const useIslandStore = create<IslandStore>((set) => ({
  state: 'compact',
  setState: (s) => set({ state: s }),
}))
