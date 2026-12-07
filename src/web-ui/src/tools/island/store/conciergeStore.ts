import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { emptyDesk, type Desk, type Ticket } from './concierge'

interface Model {
  desk: Desk
  update: (change: (d: Desk) => Desk) => void
}
// 正式运行与开发演示数据分开：开发用旧 key（含历史演示数据），
// 生产用独立 runtime key，避免把演示 ticket/消息加载进正式岛。
const STORE_KEY = import.meta.env.DEV
  ? 'ai00-x:island-concierge:v1'
  : 'ai00-x:island-concierge-runtime:v2'
export const useConcierge = create<Model>()(persist(set => ({
  desk: emptyDesk(),
  update: change => set(s => ({ desk: change(s.desk) })),
}), { name: STORE_KEY, partialize: s => ({ desk: s.desk }) }))
export function updateTicket(id: string, change: (t: Ticket) => Ticket) {
  useConcierge.getState().update(d => ({ ...d, tickets: d.tickets.map(t => t.id === id ? change(t) : t) }))
}
