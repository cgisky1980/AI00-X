import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { emptyDesk, transition, type Desk, type Ticket } from './concierge'

interface Model {
  desk: Desk
  update: (change: (d: Desk) => Desk) => void
}
// 正式运行与开发演示数据分开：开发用旧 key（含历史演示数据），
// 生产用独立 runtime key，避免把演示 ticket/消息加载进正式岛。
const STORE_KEY = import.meta.env.DEV
  ? 'ai00-x:island-concierge:v1'
  : 'ai00-x:island-concierge-runtime:v2'
/** 应用重启后，旧界面代理会话已不存在：把残留的执行中 CUA 票据收成「已停止」，避免幽灵任务停不下来。 */
function settleStaleCua(desk: Desk): Desk {
  let changed = false
  const tickets = desk.tickets.map(ticket => {
    const activePhase = ticket.phase === 'working' || ticket.phase === 'queued' || ticket.phase === 'changing' || ticket.phase === 'stopping'
    const staleApproval = ticket.phase === 'question' && Boolean(ticket.agentSessionId)
    if (!ticket.cua || (!activePhase && !staleApproval)) return ticket
    changed = true
    return transition({
      ...ticket,
      waiting: undefined,
      notes: [...ticket.notes, '应用已重启，上次界面操作已中断。'].slice(-20),
    }, 'stopped')
  })
  return changed ? { ...desk, tickets } : desk
}
export const useConcierge = create<Model>()(persist(set => ({
  desk: emptyDesk(),
  update: change => set(s => ({ desk: change(s.desk) })),
}), {
  name: STORE_KEY,
  partialize: s => ({ desk: s.desk }),
  onRehydrateStorage: () => state => {
    if (!state) return
    const settled = settleStaleCua(state.desk)
    // 写回持久化存储：否则每次启动都会读到旧的「执行中」幽灵票据。
    if (settled !== state.desk) state.update(() => settled)
  },
}))
export function updateTicket(id: string, change: (t: Ticket) => Ticket) {
  useConcierge.getState().update(d => ({ ...d, tickets: d.tickets.map(t => t.id === id ? change(t) : t) }))
}
