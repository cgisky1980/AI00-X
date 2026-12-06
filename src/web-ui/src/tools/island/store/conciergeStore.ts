import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { acknowledge, emptyDesk, type Desk, type Ticket } from './concierge'

interface Model {
  desk: Desk
  update: (change: (d: Desk) => Desk) => void
}
export const useConcierge = create<Model>()(persist(set => ({
  desk: emptyDesk(),
  update: change => set(s => ({ desk: change(s.desk) })),
}), { name: 'ai00-x:island-concierge:v1', partialize: s => ({ desk: s.desk }) }))
export function updateTicket(id: string, change: (t: Ticket) => Ticket) {
  useConcierge.getState().update(d => ({ ...d, tickets: d.tickets.map(t => t.id === id ? change(t) : t) }))
}
export function advanceDesk() {
  const { desk, update } = useConcierge.getState()
  const now = Date.now()
  if (desk.offline || !desk.tickets.some(t => t.due && t.due <= now)) return
  update(d => ({ ...d, tickets: d.tickets.map(t => acknowledge(t, t.assignment, t.due, now)) }))
}
