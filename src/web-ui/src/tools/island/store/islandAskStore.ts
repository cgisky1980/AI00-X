import { create } from 'zustand'
import { persist } from 'zustand/middleware'

/**
 * 岛上待处理提问的状态记录（按会话 + rpcId）。
 *
 * new → 首次收到；seen → 打开过气泡；later → 用户点了「稍后」；
 * resolved → 已作答或已撤回（不可复活）。只保存状态，不保存问题原文。
 */
export type IslandAskStatus = 'new' | 'seen' | 'later' | 'resolved'

export interface IslandAskEntry {
  status: IslandAskStatus
  at: number
}

export const askKeyOf = (sessionId: string, rpcId: string) => `${sessionId}:${rpcId}`

interface IslandAskStore {
  entries: Record<string, IslandAskEntry>
  /** 当前打开的气泡（askKey）。不持久化。 */
  openKey?: string
  /** 当前聚焦的待答问题（askKey），语音作答「第二个」只对它生效。 */
  focusKey?: string
  /** 当前聚焦的具体题目（批量提问里用户正看着的那道）。 */
  focusQuestionId?: string
  /** 岛与气泡共享的指针悬停标记：跨越间隙时不收起。 */
  hover: boolean
  setOpen: (key?: string) => void
  setFocus: (key?: string, questionId?: string) => void
  setFocusQuestion: (questionId?: string) => void
  setHover: (hover: boolean) => void
  markSeen: (key: string) => void
  markLater: (key: string) => void
  markResolved: (key: string) => void
  statusOf: (key: string) => IslandAskStatus
}

export const useIslandAskStore = create<IslandAskStore>()(persist((set, get) => {
  const mark = (key: string, status: IslandAskStatus) => set((s) => {
    const current = s.entries[key]?.status
    // resolved 是终态：已解决不再复活。
    if (current === 'resolved' && status !== 'resolved') return s
    if (current === status) return s
    return {
      entries: { ...s.entries, [key]: { status, at: Date.now() } },
      // 已解决后不再把语音作答指向该题；气泡本身由 IslandAskBubble 自行收起并提示原因。
      ...(status === 'resolved' && s.focusKey === key ? { focusKey: undefined, focusQuestionId: undefined } : {}),
    }
  })
  return {
    entries: {},
    hover: false,
    setOpen: (key) => set({ openKey: key }),
    setFocus: (key, questionId) => set({
      focusKey: key,
      focusQuestionId: key ? questionId : undefined,
    }),
    setFocusQuestion: (questionId) => set({ focusQuestionId: questionId }),
    setHover: (hover) => set({ hover }),
    markSeen: (key) => mark(key, 'seen'),
    markLater: (key) => mark(key, 'later'),
    markResolved: (key) => mark(key, 'resolved'),
    statusOf: (key) => get().entries[key]?.status ?? 'new',
  }
}, {
  name: 'ai00-x:island-ask-state',
  partialize: (s) => ({ entries: s.entries }),
}))
