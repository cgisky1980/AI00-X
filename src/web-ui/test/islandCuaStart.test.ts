import { beforeEach, expect, it, vi } from 'vitest'
import type { Ticket } from '../src/tools/island/store/concierge'

const mocks = vi.hoisted(() => ({
  invoke: vi.fn(), prompt: vi.fn(), create: vi.fn(), ticket: {} as Ticket,
}))
vi.mock('@tauri-apps/api/core', () => ({ invoke: mocks.invoke }))
vi.mock('@/infrastructure/api/service-api/AIApi', () => ({ aiApi: { completeOnce: vi.fn().mockRejectedValue(Error()) } }))
vi.mock('@/infrastructure/api/service-api/DshAPI', () => ({ connectMux: vi.fn(), dshSession: { prompt: mocks.prompt }, dshApproval: {} }))
vi.mock('@/infrastructure/plugins/workbenchRegistry', () => ({ getWorkbenchById: vi.fn() }))
vi.mock('@/infrastructure/plugins/workbenchSession', () => ({ createWorkbenchPresetSession: mocks.create }))
vi.mock('../src/tools/island/store/islandDispatch', () => ({ islandModel: () => 'primary' }))
vi.mock('../src/tools/island/store/islandTopicStore', () => ({ useIslandTopicStore: {} }))
vi.mock('../src/tools/todo/store/todoStore', () => ({ useTodoStore: { getState: () => ({ loaded: true, data: { projects: [] } }) } }))
vi.mock('../src/tools/island/store/conciergeStore', () => ({
  useConcierge: { getState: () => ({ desk: { tickets: [mocks.ticket] } }) },
  updateTicket: (_id: string, change: (ticket: Ticket) => Ticket) => { mocks.ticket = change(mocks.ticket) },
}))
import { answerIslandCua, startIslandCua } from '../src/tools/island/store/islandCua'

beforeEach(() => {
  vi.clearAllMocks()
  mocks.ticket = { id: 't', notes: [] } as unknown as Ticket
  mocks.invoke.mockImplementation(async command => command === 'island_list_windows' ? [] : command === 'island_cua_workspace' ? 'C:/island' :
    { windowId: '1', title: '浏览器', rect: { left: 0, top: 0, width: 800, height: 600 } })
  mocks.create.mockResolvedValue('session')
})

it('当前窗口已知时直接把原话交给执行器', async () => {
  const text = '打开当前页的第二篇文章'
  expect(await startIslandCua('t', text)).toBe('started')
  expect(mocks.prompt).toHaveBeenCalledWith('session', expect.stringContaining(text))
  expect(mocks.ticket.cua?.scope).toBeUndefined()
})
it.each(['点击另一个窗口的按钮', '把这页保存到当前项目'])('具体目标未确定时等待补充：%s', async text => {
  expect(await startIslandCua('t', text)).toBe('confirm')
  expect(mocks.create).not.toHaveBeenCalled()
  expect(mocks.ticket.waiting).toMatch(/哪个窗口|哪个项目目录/)
})
it('口头补充窗口后接回原指令，只启动一次', async () => {
  const original = '点击另一个窗口的按钮'
  expect(await startIslandCua('t', original)).toBe('confirm')
  mocks.invoke.mockImplementation(async command => command === 'island_list_windows'
    ? [{ windowId: '2', title: '记事本', processName: 'notepad.exe' }]
    : command === 'island_cua_workspace' ? 'C:/island'
    : { windowId: '2', title: '记事本', rect: { left: 0, top: 0, width: 800, height: 600 } })
  expect(await answerIslandCua(mocks.ticket, '就用记事本。')).toBe('开始操作。')
  expect(mocks.prompt).toHaveBeenCalledTimes(1)
  expect(mocks.prompt).toHaveBeenCalledWith('session', expect.stringContaining(original))
})
