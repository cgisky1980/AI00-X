import { create } from 'zustand'

/**
 * 灵岛内任务通知（替代左下角 NotificationContainer 的任务/提醒弹窗）。
 *
 * 岛开启时 TodoOverlay 通过 `setTaskNoticeRoute` 接管 `notifyTask`：通知不再弹
 * 左下角浮层，而是进入这里，由岛 L2 的单行待办提示展示标题/正文/主操作与关闭；
 * 动作回调（去批准 / 去查看 / 继续执行…）仍在 overlay 窗口内执行，保留入口。
 */
export interface IslandNoticeAction {
  label: string
  onClick: () => void
  variant?: 'primary' | 'secondary'
}

export interface IslandNotice {
  id: string
  title: string
  message: string
  tone: 'info' | 'warning' | 'error'
  /** 毫秒；0 = 常驻（直到动作执行或手动关闭）。 */
  duration: number
  actions?: IslandNoticeAction[]
  createdAt: number
}

interface IslandNoticeState {
  notices: IslandNotice[]
}

export const useIslandNoticeStore = create<IslandNoticeState>(() => ({ notices: [] }))

const timers = new Map<string, ReturnType<typeof setTimeout>>()
let seq = 0

export function pushIslandNotice(input: {
  title: string
  message: string
  tone: IslandNotice['tone']
  duration: number
  actions?: IslandNoticeAction[]
}): string {
  const id = `island-notice-${Date.now()}-${seq++}`
  const notice: IslandNotice = { id, createdAt: Date.now(), ...input }
  useIslandNoticeStore.setState(state => ({ notices: [...state.notices, notice] }))
  if (input.duration > 0) {
    const timer = setTimeout(() => {
      timers.delete(id)
      dismissIslandNotice(id)
    }, input.duration)
    timers.set(id, timer)
  }
  return id
}

export function dismissIslandNotice(id: string): void {
  const timer = timers.get(id)
  if (timer) {
    clearTimeout(timer)
    timers.delete(id)
  }
  useIslandNoticeStore.setState(state => {
    const next = state.notices.filter(notice => notice.id !== id)
    return next.length === state.notices.length ? state : { notices: next }
  })
}

/** 清空全部岛内通知与计时器（关闭灵动岛时调用，避免再次开启时冒出过期提示）。 */
export function clearIslandNotices(): void {
  for (const timer of timers.values()) clearTimeout(timer)
  timers.clear()
  if (useIslandNoticeStore.getState().notices.length > 0) {
    useIslandNoticeStore.setState({ notices: [] })
  }
}

/** 点击提示行/列表项：执行主操作并收起该通知（与 NotificationItem 行为一致）。 */
export function runIslandNotice(notice: IslandNotice): void {
  const action = notice.actions?.[0]
  dismissIslandNotice(notice.id)
  action?.onClick()
}

/** `notify.ts` 的接管路由：岛开启时 TodoOverlay 注册，关闭/卸载时注销。 */
export const islandTaskNoticeRoute = {
  notify: (input: {
    title: string
    message: string
    tone: IslandNotice['tone']
    duration: number
    actions?: IslandNoticeAction[]
  }): string => pushIslandNotice(input),
  dismiss: (id: string): void => dismissIslandNotice(id),
}
