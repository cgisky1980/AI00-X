import { invoke, isTauri } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'
import { useWorkbenchTaskStore } from '@/app/scenes/tasks/workbenchTaskStore'
import { requestWorkbenchTaskFocus } from '@/infrastructure/plugins/workbenchSession'
import { WindowAPI } from '@/infrastructure/windows/WindowAPI'
import type { WorkbenchProject } from '../../todo/api/types'
import { useTodoStore } from '../../todo/store/todoStore'
import { PLAN_APPROVAL_WAITING, active, transition, type Ticket } from './concierge'
import { updateTicket, useConcierge } from './conciergeStore'

export interface ProjectBinding { id: string; name: string }

type TagTask = { id: string; archivedAt?: number | null; completedAt?: number | null }

/**
 * 岛上任务标签的可见性（2026-12-16 重新规划）：
 * - 挂在真实任务卡上的标签只展示「任务卡还在、未归档、未验收」的；同一任务只留最新一张签名；
 *   任务卡被删除后标签自动收起，不再出现点不动也删不掉的死标签。
 * - 不建任务卡的岛内操作（界面操作 / 打开网页）只在未结束时展示。
 */
export function liveIslandTickets(
  tickets: readonly Ticket[],
  tasks: readonly TagTask[],
  todoLoaded: boolean,
): Ticket[] {
  const byId = new Map(tasks.map(task => [task.id, task]))
  const seen = new Set<string>()
  const out: Ticket[] = []
  for (const ticket of tickets) {
    if (ticket.dismissed) continue
    if (ticket.taskId) {
      if (!todoLoaded) continue
      const task = byId.get(ticket.taskId)
      if (!task || task.archivedAt || task.completedAt) continue
      if (seen.has(ticket.taskId)) continue
      seen.add(ticket.taskId)
      out.push(ticket)
      continue
    }
    if (ticket.cua || ticket.browserUrl) {
      if (['done', 'stopped', 'failed'].includes(ticket.phase)) continue
      out.push(ticket)
      continue
    }
    if (active(ticket) && ticket.phase !== 'failed') out.push(ticket)
  }
  return out
}

/** 把已失效的标签票收起（任务卡被删除/已验收/已归档、岛内操作已结束），避免残留死标签。 */
function pruneDeadTickets(tasks: readonly TagTask[]): void {
  const desk = useConcierge.getState().desk
  const live = new Set(liveIslandTickets(desk.tickets, tasks, true).map(ticket => ticket.id))
  const dead = new Set(desk.tickets.filter(ticket => !ticket.dismissed && !live.has(ticket.id)).map(ticket => ticket.id))
  if (!dead.size) return
  useConcierge.getState().update(d => ({
    ...d,
    tickets: d.tickets.map(ticket => dead.has(ticket.id) ? { ...ticket, dismissed: true } : ticket),
  }))
}

function isExplicitProjectMention(text: string) {
  return /项目|工程|仓库|放进|放到|送到|归属/.test(text)
}

/**
 * 把委托绑定到真实项目。
 *
 * 只认显式证据：项目名/目录名出现在句子中，或写了存在的绝对路径。
 * 「当前打开的项目」只作线索，不自动绑定（避免交付位置被静默改变）。
 */
export async function resolveProjectBinding(text: string): Promise<ProjectBinding | undefined> {
  if (!isTauri()) return undefined
  const state = useTodoStore.getState()
  if (!state.loaded) await state.load()
  const projects = useTodoStore.getState().data.projects
  if (!projects.length) return undefined
  const lower = text.toLowerCase()
  const explicit = isExplicitProjectMention(text)
  const hits = projects
    .filter(project => {
      const name = project.name.trim()
      const nameHit = name.length >= 2 && lower.includes(name.toLowerCase())
      const dirHit = project.dir.trim().length >= 3 && lower.includes(project.dir.toLowerCase())
      return dirHit || (nameHit && (explicit || name.length >= 3))
    })
    .sort((a, b) => b.name.length - a.name.length)
  if (hits.length) {
    return { id: hits[0].id, name: hits[0].name }
  }
  const pathMatch = text.match(/[A-Za-z]:[\\/][^\s，。；;、]+/)
  if (!pathMatch) return undefined
  const dir = pathMatch[0].replace(/[\\/]+$/, '')
  const existing = projects.find(project => project.dir.toLowerCase() === dir.toLowerCase())
  if (existing) return { id: existing.id, name: existing.name }
  try {
    const exists = await invoke<boolean>('check_path_exists', { request: { path: dir } })
    if (!exists) return undefined
    const project: WorkbenchProject = useTodoStore.getState().createProject({ dir })
    return { id: project.id, name: project.name }
  } catch {
    return undefined
  }
}

/** 灵动岛只能创建内置任务工作台任务；其他工作台只向灵动岛通知，不接受岛内新建。 */
export const ISLAND_TASK_WORKBENCH_ID = 'tasks'

/** 灵动岛标签类别：任务 / 其他工作台通知 / 岛内操作（图标与配色据此区分）。 */
export type IslandTicketKind = 'task' | 'workbench' | 'island'

/**
 * 判断一张灵岛标签票的类别：
 * - task：内置任务工作台任务（灵动岛新建的只能是这种）；
 * - workbench：其他工作台/项目主动通知到灵动岛（workbenchId 非 tasks）；
 * - island：岛内操作（界面代理/网页操作，不建任务卡）。
 */
export function islandTicketKind(
  ticket: Pick<Ticket, 'workbenchId' | 'taskId' | 'cua' | 'browserUrl'>,
  task?: { workbenchId?: string },
): IslandTicketKind {
  const workbenchId = task?.workbenchId ?? ticket.workbenchId
  if (workbenchId && workbenchId !== ISLAND_TASK_WORKBENCH_ID) return 'workbench'
  if (!ticket.taskId && (ticket.cua || ticket.browserUrl)) return 'island'
  return 'task'
}

/** 委托受理时就在正确位置建真实工作台任务卡（不启动 DSH 会话）。 */
export async function createIslandTask(ticket: Ticket): Promise<string | undefined> {
  if (!isTauri()) return undefined
  const state = useTodoStore.getState()
  if (!state.loaded) await state.load()
  const task = useTodoStore.getState().createWorkbenchTask({
    title: ticket.title,
    notes: ticket.request,
    workbenchId: ISLAND_TASK_WORKBENCH_ID,
    ...(ticket.projectId ? { projectId: ticket.projectId } : {}),
    ...(ticket.executionMode ? { executionMode: ticket.executionMode } : {}),
  })
  return task.id
}

export async function openReview(ticket: Ticket) {
  if (!isTauri()) throw new Error('请在桌面窗口打开计划卡；此处可预览演示产物。')
  if (!useTodoStore.getState().loaded) await useTodoStore.getState().load()
  const store = useTodoStore.getState()
  let taskId = (ticket.taskId ?? ticket.workbenchId)
  if (!taskId) {
    const task = store.addTask('演示 · ' + ticket.title)
    taskId = task.id
    updateTicket(ticket.id, t => ({ ...t, taskId: task.id }))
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
/**
 * 计划已写好但还没被人类批准：岛上只提示，批准入口仍在工作台计划卡。
 * DSH 的真实提问更具体，出现时优先保留提问文案。
 */
function markPlanPending(ticket: Ticket, taskId: string) {
  if (ticket.phase === 'stopped') return
  const task = useTodoStore.getState().data.tasks.find(t => t.id === taskId)
  if (!task || task.origin !== 'workbench') return
  if (task.archivedAt || task.completedAt || task.agentCompletedAt || task.planApprovedAt) return
  updateTicket(ticket.id, t => {
    if (t.waiting?.includes('DSH 等待你回答')) return t
    if (t.approvalPending && t.waiting === PLAN_APPROVAL_WAITING) return t
    return transition({ ...t, approvalPending: true, waiting: PLAN_APPROVAL_WAITING }, 'question')
  })
}

/** 批准/完成/归档后清掉岛上的待批准提示；批准后回到执行态。 */
function syncPlanApproval() {
  const tasks = useTodoStore.getState().data.tasks
  for (const ticket of useConcierge.getState().desk.tickets) {
    if (!ticket.approvalPending || !(ticket.taskId ?? ticket.workbenchId)) continue
    const task = tasks.find(t => t.id === (ticket.taskId ?? ticket.workbenchId))
    if (!task) continue
    if (!task.planApprovedAt && !task.completedAt && !task.archivedAt) continue
    updateTicket(ticket.id, t => {
      const next = {
        ...t,
        approvalPending: false,
        ...(t.waiting === PLAN_APPROVAL_WAITING ? { waiting: undefined } : {}),
      }
      return t.waiting === PLAN_APPROVAL_WAITING && task.planApprovedAt && t.phase === 'question'
        ? transition(next, 'working')
        : next
    })
  }
}

/** 把工作台会话的实时运行态回流到岛上（需要你 / 执行中 / 失败）。 */
function syncRuntime() {
  syncPlanApproval()
  const runtime = useWorkbenchTaskStore.getState().runtime
  const { planReviews } = useWorkbenchTaskStore.getState()
  const { agentQuestions, agentQueues } = useTodoStore.getState()
  for (const ticket of useConcierge.getState().desk.tickets) {
    if (!ticket.agentSessionId || ticket.phase === 'stopped') continue
    const queueCount = agentQueues[ticket.agentSessionId] ?? 0
    if (ticket.agentQueueCount !== queueCount) {
      updateTicket(ticket.id, t => ({ ...t, agentQueueCount: queueCount }))
    }
    const state = runtime[ticket.agentSessionId]
    if (!state) continue
    if (state.failed) {
      if (ticket.phase !== 'failed') {
        updateTicket(ticket.id, t => {
          const next = transition(t, 'failed')
          const detail = state.lastError?.message
          return detail ? { ...next, notes: [...t.notes, `DSH: ${detail}`] } : next
        })
      }
      continue
    }
    if (state.asking) {
      // 真实问题文本与 rpcId 从常驻 mux 的问题批次取；批次还没到时退回通用文案。
      const batch = agentQuestions[ticket.agentSessionId]?.[0]
      const first = batch?.questions?.[0]?.question?.trim().slice(0, 60)
      const waiting = first ? `DSH 等待你回答：${first}` : 'DSH 等待你回答（请在工作台处理）'
      const rpcId = batch?.rpcId
      if (ticket.phase !== 'question') {
        updateTicket(ticket.id, t => transition({
          ...t,
          waiting,
          agentQuestionRpcId: rpcId,
        }, 'question'))
      } else if (ticket.waiting !== waiting || ticket.agentQuestionRpcId !== rpcId) {
        updateTicket(ticket.id, t => ({ ...t, waiting, agentQuestionRpcId: rpcId }))
      }
      continue
    }
    // exit_plan_mode 等审批：计划卡才是批准入口，岛上只提示「需要你」。
    if (planReviews[ticket.agentSessionId] && (ticket.taskId ?? ticket.workbenchId)) {
      const task = useTodoStore.getState().data.tasks.find(t => t.id === (ticket.taskId ?? ticket.workbenchId))
      if (task && !task.planApprovedAt && !task.completedAt && !task.archivedAt) {
        markPlanPending(ticket, task.id)
        continue
      }
    }
    if (state.running && !['working', 'review', 'done', 'stopping', 'stopped'].includes(ticket.phase)) {
      updateTicket(ticket.id, t => transition({
        ...t,
        waiting: undefined,
        agentQuestionRpcId: undefined,
      }, 'working'))
    }
  }
}

export function followWorkbench() {
  let unlistenPlan: (() => void) | undefined
  if (isTauri()) {
    // 计划写盘 → 岛上提示「计划待批准」；批准复位会再次触发，届时检查 planApprovedAt。
    void listen<{ taskId?: string }>('todo-plan-updated', event => {
      const taskId = event.payload?.taskId
      if (!taskId) return
      // 计划写盘与「批准复位」是两次写入：等后者落定再判。
      setTimeout(() => {
        const ticket = useConcierge.getState().desk.tickets.find(t => (t.taskId ?? t.workbenchId) === taskId)
        if (ticket) markPlanPending(ticket, taskId)
      }, 900)
    })
      .then(un => { unlistenPlan = un })
      .catch(() => {})
  }
  const todoSubscription = useTodoStore.subscribe((next, previous) => {
    if (next.data === previous.data) {
      // 问题批次/队列帧不改变 data，但会改变岛上「需要你」的文案与队列数。
      if (next.agentQuestions !== previous.agentQuestions || next.agentQueues !== previous.agentQueues) {
        syncRuntime()
      }
      return
    }
    for (const ticket of useConcierge.getState().desk.tickets) {
      if (!(ticket.taskId ?? ticket.workbenchId)) continue
      const task = next.data.tasks.find(t => t.id === (ticket.taskId ?? ticket.workbenchId))
      // 工作台打开真实任务后会创建 dsh 会话；把会话 ID 回流到岛上，
      // 让委托、项目、会话三者可核对（队列/问题回执仍由工作台负责）。
      if (task?.agentSessionId && ticket.agentSessionId !== task.agentSessionId) {
        updateTicket(ticket.id, t => ({ ...t, agentSessionId: task.agentSessionId }))
      }
      if (task?.completedAt && ticket.phase === 'review') updateTicket(ticket.id, t => transition(t, 'done'))
      else if (ticket.phase === 'done' && task?.agentCompletedAt && !task.completedAt) updateTicket(ticket.id, t => transition(t, 'review'))
      else if (ticket.phase === 'review' && task && !task.agentCompletedAt &&
        previous.data.tasks.find(t => t.id === task.id)?.agentCompletedAt) updateTicket(ticket.id, t => transition(t, 'working'))
    }
    if (next.loaded) pruneDeadTickets(next.data.tasks)
    syncRuntime()
  })
  const runtimeSubscription = useWorkbenchTaskStore.subscribe(() => syncRuntime())
  // 任务标签与任务卡对齐：启动时保证读到任务数据，已失效标签（任务卡已删/已验收）自动收起。
  const todo = useTodoStore.getState()
  if (todo.loaded) pruneDeadTickets(todo.data.tasks)
  else void todo.load()
  syncRuntime()
  return () => {
    unlistenPlan?.()
    todoSubscription()
    runtimeSubscription()
  }
}
