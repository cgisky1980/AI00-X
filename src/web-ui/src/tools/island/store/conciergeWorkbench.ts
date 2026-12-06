import { invoke, isTauri } from '@tauri-apps/api/core'
import { requestWorkbenchTaskFocus } from '@/infrastructure/plugins/workbenchSession'
import { WindowAPI } from '@/infrastructure/windows/WindowAPI'
import { useTodoStore } from '../../todo/store/todoStore'
import { transition, type Ticket } from './concierge'
import { updateTicket, useConcierge } from './conciergeStore'

export async function openReview(ticket: Ticket) {
  if (!isTauri()) throw new Error('请在桌面窗口打开计划卡；此处可预览演示产物。')
  if (!useTodoStore.getState().loaded) await useTodoStore.getState().load()
  const store = useTodoStore.getState()
  let taskId = ticket.workbenchId
  if (!taskId) {
    const task = store.addTask('演示 · ' + ticket.title)
    taskId = task.id
    updateTicket(ticket.id, t => ({ ...t, workbenchId: task.id }))
  }
  if (ticket.phase === 'review') {
    const task = store.data.tasks.find(t => t.id === taskId)
    if (!task?.agentCompletedAt && !task?.completedAt) {
      const markdown = ['## 目标', ticket.title, '## 交付物', ticket.result, '## 验收', '- [ ] 已核对演示交付物及范围'].join('\n\n')
      await invoke('todo_plan_set', { taskId, markdown })
      store.updateTask(taskId, { origin: 'workbench', notes: ticket.result, planApprovedAt: Date.now(), agentCompletedAt: Date.now() })
    }
  }
  // A cold workbench reads the shared file. Wait for the debounced save before focusing it.
  for (let i = 0; i < 20; i++) {
    const data = await invoke<{ tasks?: { id: string; agentCompletedAt?: number }[] }>('todo_store_get')
    if (data?.tasks?.some(t => t.id === taskId && (ticket.phase !== 'review' || t.agentCompletedAt))) {
      requestWorkbenchTaskFocus(taskId)
      await WindowAPI.open('workbench')
      return
    }
    await new Promise(resolve => setTimeout(resolve, 150))
  }
  throw new Error('计划卡尚未保存，请重试。')
}
export function followWorkbench() {
  return useTodoStore.subscribe((next, previous) => {
    if (next.data === previous.data) return
    for (const ticket of useConcierge.getState().desk.tickets) {
      if (!ticket.workbenchId) continue
      const task = next.data.tasks.find(t => t.id === ticket.workbenchId)
      if (task?.completedAt && ticket.phase === 'review') updateTicket(ticket.id, t => transition(t, 'done'))
      else if (ticket.phase === 'done' && task?.agentCompletedAt && !task.completedAt) updateTicket(ticket.id, t => transition(t, 'review'))
      else if (ticket.phase === 'review' && task && !task.agentCompletedAt &&
        previous.data.tasks.find(t => t.id === task.id)?.agentCompletedAt) updateTicket(ticket.id, t => transition(t, 'working'))
    }
  })
}
