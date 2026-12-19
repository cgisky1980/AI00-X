import { beforeEach, expect, it, vi } from 'vitest'
import type { Ticket } from '../src/tools/island/store/concierge'
import type { DshMuxFrame } from '../src/infrastructure/api/service-api/DshAPI'

const mocks = vi.hoisted(() => ({
  invoke: vi.fn(), prompt: vi.fn(), create: vi.fn(), list: vi.fn(), models: vi.fn(), verify: vi.fn(), appendMessage: vi.fn(), ticket: {} as Ticket,
  cuaModel: undefined as string | undefined,
  frame: undefined as unknown as (frame: DshMuxFrame, rpc: string) => Promise<void>,
}))
const storage = vi.hoisted(() => {
  const map = new Map<string, string>()
  return {
    getItem: (key: string) => map.get(key) ?? null,
    setItem: (key: string, value: string) => { map.set(key, value) },
    removeItem: (key: string) => { map.delete(key) },
    clear: () => map.clear(),
  }
})
vi.mock('@tauri-apps/api/core', () => ({ invoke: mocks.invoke }))
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn().mockResolvedValue(() => {}) }))
vi.mock('@/shared/utils/logger', () => ({
  createLogger: () => ({ debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn() }),
}))
vi.mock('@/shared/types/tool-result', () => ({ parseToolResult: () => undefined }))
vi.mock('@/infrastructure/api/service-api/AIApi', () => ({ aiApi: { completeOnce: mocks.verify } }))
vi.mock('@/infrastructure/api/service-api/DshAPI', () => ({
  connectMux: (handler: typeof mocks.frame) => {
    mocks.frame = handler
    return {
      lastActivity: () => Date.now(),
      // follow 立即回执订阅成功，避免测试里等 20s 订阅超时。
      follow: (sessionId: string) => { queueMicrotask(() => { void mocks.frame({ type: 'session/subscribed', sessionId } as DshMuxFrame, 'rpc') }) },
      restart: vi.fn(),
      close: vi.fn(),
    }
  },
  broadcastHostFrame: vi.fn(),
  dshEngine: { onPhase: vi.fn().mockResolvedValue(() => {}) },
  dshSession: {
    prompt: mocks.prompt, list: mocks.list, cancel: vi.fn().mockResolvedValue(undefined),
    models: mocks.models,
  }, dshApproval: {},
}))
vi.mock('@/infrastructure/plugins/workbenchRegistry', () => ({ getWorkbenchById: vi.fn() }))
vi.mock('@/infrastructure/plugins/workbenchSession', () => ({ createWorkbenchPresetSession: mocks.create }))
vi.mock('@/infrastructure/config/services/ConfigManager', () => ({
  configManager: { getConfig: vi.fn().mockRejectedValue(new Error('config unavailable')) },
}))
vi.mock('../src/tools/island/store/islandDispatch', () => ({
  islandModel: () => 'primary',
  islandComplete: (request: unknown) => mocks.verify(request),
  islandCuaModel: () => mocks.cuaModel,
  isLocalEngineModel: () => false,
  takeDecisionLatency: () => undefined,
}))
vi.mock('../src/tools/island/store/islandTopicStore', () => ({
  useIslandTopicStore: { getState: () => ({ appendMessage: mocks.appendMessage, linkTask: vi.fn() }) },
}))
vi.mock('../src/tools/todo/store/todoStore', () => ({ useTodoStore: { getState: () => ({ loaded: true, data: { projects: [] } }) } }))
vi.mock('../src/tools/island/store/conciergeStore', () => ({
  useConcierge: { getState: () => ({ desk: { tickets: [mocks.ticket] } }) },
  updateTicket: (_id: string, change: (ticket: Ticket) => Ticket) => { mocks.ticket = change(mocks.ticket) },
}))
import { analyzeCuaScope, answerIslandCua, detectScopeRefs, startIslandCua, stopIslandCua, subscribeIslandCuaNarration } from '../src/tools/island/store/islandCua'

beforeEach(() => {
  vi.clearAllMocks()
  storage.clear()
  vi.stubGlobal('localStorage', storage)
  mocks.prompt.mockResolvedValue(undefined)
  mocks.models.mockResolvedValue({ groups: [] })
  mocks.cuaModel = undefined
  mocks.verify.mockRejectedValue(Error())
  mocks.ticket = { id: 't', notes: [] } as unknown as Ticket
  mocks.invoke.mockImplementation(async command => command === 'island_list_windows' ? [] : command === 'island_cua_workspace' ? 'C:/island' :
    { windowId: '1', title: '浏览器', rect: { left: 0, top: 0, width: 800, height: 600 } })
  mocks.create.mockResolvedValue('session')
})

it('当前窗口已知时直接把原话交给执行器', async () => {
  const text = '打开当前页的第二篇文章'
  expect(await startIslandCua('t', text)).toBe('started')
  expect(mocks.prompt).toHaveBeenCalledWith('session', expect.stringContaining(text), { requestId: 't' })
  expect(mocks.ticket.cua?.scope).toBeUndefined()
})
it('CUA 默认优先使用千问4 35B 模型', async () => {
  mocks.models.mockResolvedValue({ groups: [{ models: [{ id: 'ai00s:deepseek-v4.1-flash-1214' }, { id: 'ai00s:qwen4-35b-a3b' }] }] })
  expect(await startIslandCua('t', '打开当前页的第二篇文章')).toBe('started')
  expect(mocks.create).toHaveBeenCalledWith(expect.anything(), 'island-cua', 'ai00s:qwen4-35b-a3b', expect.anything())
})
it('准备引擎期间停止后不会创建会话', async () => {
  const invoke = mocks.invoke.getMockImplementation()!
  let ready!: () => void
  mocks.invoke.mockImplementation(command => command === 'dsh_ensure_ready'
    ? new Promise<void>(resolve => { ready = resolve }) : invoke(command))
  const starting = startIslandCua('t', '打开当前页的第二篇文章')
  await vi.waitFor(() => expect(ready).toBeDefined())
  await stopIslandCua('t')
  ready()
  await starting
  expect(mocks.ticket.phase).toBe('stopped')
  expect(mocks.create).not.toHaveBeenCalled()
})
it.each(['点击另一个窗口的按钮', '把这页保存到当前项目'])('具体目标未确定时等待补充：%s', async text => {
  expect(await startIslandCua('t', text)).toBe('confirm')
  expect(mocks.create).not.toHaveBeenCalled()
  expect(mocks.ticket.waiting).toMatch(/哪个窗口|哪个项目目录/)
})
it('点名文件资源管理器查看当前文件夹：应用内文件夹不触发项目目录追问，也不调范围分析模型', async () => {
  mocks.invoke.mockImplementation(async command => command === 'island_list_windows'
    ? [{ windowId: 'exp', title: '此电脑 - 文件资源管理器', processName: 'explorer.exe', className: 'CabinetWClass', rect: { left: 0, top: 0, width: 900, height: 600 } }]
    : command === 'island_cua_workspace' ? 'C:/island'
    : { windowId: 'exp', title: '此电脑 - 文件资源管理器', rect: { left: 0, top: 0, width: 900, height: 600 } })
  expect(await startIslandCua('t', '看看文件资源管理器里当前文件夹有哪些文件')).toBe('started')
  expect(mocks.verify).not.toHaveBeenCalled()
})
it('范围分析模型把「当前文件夹」误判成项目目录/文件时按词面纠正', async () => {
  mocks.verify.mockResolvedValue({
    text: JSON.stringify({ references: ['当前文件夹'], windowRef: 'current', projectRef: true, fileRef: true, missing: [] }),
  })
  const refs = await analyzeCuaScope('看看当前文件夹有哪些文件')
  expect(refs.projectRef).toBe(false)
  expect(refs.fileRef).toBe(false)
})
it('「这个文件夹」是窗口内目录而非文件指代，不触发项目目录追问', () => {
  const folder = detectScopeRefs('看看资源管理器里这个文件夹都有什么文件')
  expect(folder.projectRef).toBe(false)
  expect(folder.fileRef).toBe(false)
  expect(detectScopeRefs('把这个文件删掉').fileRef).toBe(true)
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
  expect(mocks.prompt).toHaveBeenCalledWith('session', expect.stringContaining(original), { requestId: 't' })
})

it('口令点名 QQ 且有多个同名窗口：自动挑主窗口启动，不追问「要操作哪个窗口」', async () => {
  mocks.invoke.mockImplementation(async command => command === 'island_list_windows'
    ? [
      { windowId: 'qq-chat', title: 'QQ', processName: 'QQ.exe', className: 'ChatWnd', rect: { left: 0, top: 0, width: 520, height: 420 } },
      { windowId: 'qq-main', title: 'QQ', processName: 'QQ.exe', className: 'MainWnd', rect: { left: 0, top: 0, width: 1020, height: 760 } },
    ]
    : command === 'island_cua_workspace' ? 'C:/island'
    : { windowId: 'qq-main', title: 'QQ', rect: { left: 0, top: 0, width: 1020, height: 760 } })
  expect(await startIslandCua('t', '到QQ里面找一下RWKV技术研发群发一句hello')).toBe('started')
  expect(mocks.invoke).toHaveBeenCalledWith('island_capture_window', { windowId: 'qq-main' })
  expect(mocks.create).toHaveBeenCalledTimes(1)
})

it('点名微信但窗口一时不在列表：唤起微信后自动重试匹配并启动，不追问', async () => {
  let listed = 0
  mocks.invoke.mockImplementation(async command => {
    if (command === 'island_list_windows') {
      listed += 1
      return listed === 1 ? [] : [
        { windowId: 'wx-main', title: '微信', processName: 'Weixin.exe', className: 'mmui::MainWindow', rect: { left: 0, top: 0, width: 1200, height: 860 } },
      ]
    }
    if (command === 'island_focus_app') return { ok: true, message: '已切换到正在运行的「微信」。', target: '微信' }
    if (command === 'island_cua_workspace') return 'C:/island'
    return { windowId: 'wx-main', title: '微信', rect: { left: 0, top: 0, width: 1200, height: 860 } }
  })
  expect(await startIslandCua('t', '找下微信窗口然后找一下刘潇')).toBe('started')
  expect(mocks.invoke).toHaveBeenCalledWith('island_focus_app', { request: { query: '微信' } })
  expect(mocks.invoke).toHaveBeenCalledWith('island_capture_window', { windowId: 'wx-main' })
  expect(mocks.prompt).toHaveBeenCalledWith('session', expect.stringContaining('找下微信窗口然后找一下刘潇'), { requestId: 't' })
})

it('点名微信但找不到窗口：直接说微信窗口没找到，不泛问要操作哪个窗口', async () => {
  mocks.invoke.mockImplementation(async command => {
    if (command === 'island_list_windows') return []
    if (command === 'island_focus_app') return { ok: false, message: '没有找到应用「微信」。' }
    if (command === 'island_cua_workspace') return 'C:/island'
    return { windowId: '1', title: '桌面', rect: { left: 0, top: 0, width: 800, height: 600 } }
  })
  expect(await startIslandCua('t', '找下微信窗口然后找一下刘潇')).toBe('confirm')
  expect(mocks.create).not.toHaveBeenCalled()
  expect(mocks.ticket.waiting).toContain('没有找到微信窗口')
  expect(mocks.ticket.waiting).not.toBe('要操作哪个窗口？')
})

it('追问后回答「微信」仍找不到窗口：明确说微信窗口没打开，不列无关候选', async () => {
  mocks.invoke.mockImplementation(async command => {
    if (command === 'island_list_windows') {
      return [{ windowId: 'chrome', title: 'YouTube - Google Chrome', processName: 'chrome.exe', rect: { left: 0, top: 0, width: 1000, height: 700 } }]
    }
    if (command === 'island_focus_app') return { ok: false, message: '没有找到应用「微信」。' }
    if (command === 'island_cua_workspace') return 'C:/island'
    return { windowId: '1', title: '浏览器', rect: { left: 0, top: 0, width: 800, height: 600 } }
  })
  expect(await startIslandCua('t', '点击另一个窗口的按钮')).toBe('confirm')
  expect(await answerIslandCua(mocks.ticket, '微信。')).toContain('还没有找到微信窗口')
  expect(mocks.create).not.toHaveBeenCalled()
})

it.each([true, false])('建会话超时后按请求目录恢复，空会话=%s', async blank => {
  mocks.create.mockImplementationOnce(async (_dir, _preset, _model, recover) =>
    (await recover(Error('signal timed out'))).sessionId)
  mocks.list.mockResolvedValue({ items: [
    { cwd: 'C:/other', sessionId: 'unrelated', blank: true },
    { cwd: 'C:\\island', sessionId: 'recovered', blank, running: !blank },
  ] })
  expect(await startIslandCua('t', '查看当前窗口')).toBe('started')
  expect(mocks.ticket.agentSessionId).toBe('recovered')
  expect(mocks.create).toHaveBeenCalledTimes(1)
  expect(mocks.prompt).toHaveBeenCalledTimes(blank ? 1 : 0)
})

async function event(type: string, data: unknown) {
  await mocks.frame({ type: 'session/event', sessionId: 'session', event: { type, data } } as DshMuxFrame, 'rpc')
}

async function tool(name: string, callId: string, text: string) {
  await event('tool/call', { name, callId })
  await event('tool/result', { message: { source: { callId }, content: [{ type: 'text', text }] } })
}

it('每一步都有语音口述，停止时明确播报', async () => {
  const lines: string[] = []
  const unsubscribe = subscribeIslandCuaNarration(line => lines.push(line.text))
  try {
    await startIslandCua('t', '回复 BO 的留言')
    await tool('mcp__cua_driver__click', 'click', 'ok')
    await stopIslandCua('t')
  } finally {
    unsubscribe()
  }
  expect(lines.some(line => line.includes('我们来看看界面'))).toBe(true)
  expect(lines).toContain('好，我先点一下界面上的控件。')
  expect(lines).toContain('好，界面操作已经停下来了')
})

it('口语「操作要停止」也能停止界面操作', async () => {
  await startIslandCua('t', '查看当前窗口')
  expect(await answerIslandCua(mocks.ticket, '操作要停止。')).toBe('已请求停止这次操作。')
  expect(mocks.ticket.phase).toBe('stopped')
})

it('最后一步 run_steps observe 的观察可用于验收，不再误判失败', async () => {
  await startIslandCua('t', '发送 hello 到群聊')
  mocks.verify.mockClear()
  const sent = 'run_steps: 1/1 steps ok\nobservation: window_id=1\n- Text "顾真牛"\n- Text "hello，大家好。"'
  await tool('mcp__cua_driver__run_steps', 'send', sent)
  mocks.verify.mockResolvedValue({ text: JSON.stringify({
    complete: true, evidenceId: 'send', quote: 'hello，大家好。', summary: '已在群聊发送 hello。',
  }) })
  await event('turn/end', {})
  expect(mocks.verify).toHaveBeenCalledWith(expect.objectContaining({
    userPrompt: expect.stringContaining('hello，大家好。'),
  }))
  expect(mocks.ticket.phase).toBe('done')
})

it('验收 JSON 带围栏/evidenceId 写错/缺 summary 时仍按引文通过', async () => {
  await startIslandCua('t', '发送 hello 到群聊')
  mocks.verify.mockClear()
  mocks.verify.mockResolvedValue({ text: '```json\n{"complete":true,"evidenceId":"wrong-id","quote":"hello，大家好。","summary":""}\n```' })
  await tool('mcp__cua_driver__get_window_state', 'read', '顾真牛: hello，大家好。')
  await event('turn/end', {})
  expect(mocks.ticket.phase).toBe('done')
  expect(mocks.ticket.result).toBe('hello，大家好。')
})

it('动作后补拍桌面截图不会让已有最终观察过期', async () => {
  await startIslandCua('t', '发送 hello 到群聊')
  mocks.verify.mockClear()
  mocks.verify.mockResolvedValue({ text: '{"complete":true,"evidenceId":"read","quote":"hello，大家好。","summary":"已发送"}' })
  await tool('mcp__cua_driver__get_window_state', 'read', '顾真牛: hello，大家好。')
  await tool('mcp__cua_driver__get_desktop_state', 'shot', 'desktop screenshot')
  await event('turn/end', {})
  expect(mocks.ticket.phase).toBe('done')
})

it.each(['只有代理自述', '观察后又输入', '引用不匹配', '有已发送回执'])('回复 BO 的最终验收：%s', async scenario => {
  await startIslandCua('t', '回复 BO 的留言')
  await mocks.frame({ type: 'session/assistant-stream', sessionId: 'session', live: { text: '已核验：已回复 BO' } } as DshMuxFrame, 'rpc')
  const sent = 'BO 的会话：我：收到（已发送）'
  if (scenario !== '只有代理自述') await tool('mcp__cua_driver__get_window_state', 'read', sent)
  if (scenario === '观察后又输入') await tool('mcp__cua_driver__type_text', 'write', 'OK')
  mocks.verify.mockResolvedValue({ text: JSON.stringify({
    complete: true, evidenceId: 'read', quote: scenario === '引用不匹配' ? '不存在的引文' : sent, summary: '已回复 BO。',
  }) })
  await event('turn/end', {})
  // 只有自述/只读取且验收不通过 → 仍判失败；已执行写操作但验收没确认 → 完成态请用户核对。
  expect(mocks.ticket.phase).toBe(scenario === '有已发送回执' || scenario === '观察后又输入' ? 'done' : 'failed')
  if (scenario === '观察后又输入') expect(mocks.ticket.result).toContain('核对')
})

it('操作已执行但界面文字无法核验（Qt 窗口 UIA 为空）：完成态提示核对，不报未能完成操作', async () => {
  await startIslandCua('t', '在会话里找到刘潇并打开聊天')
  await mocks.frame({ type: 'session/assistant-stream', sessionId: 'session', live: { text: '在微信会话列表中找到了“刘潇”，已打开与他的聊天窗口。已核验：微信会话标题为“刘潇”。' } } as DshMuxFrame, 'rpc')
  await tool('mcp__cua_driver__get_window_state', 'read', 'window_id=1247656 pid=56392 elements=0 snapshot_id=s00000001 Screenshot size: 1568x1465 px')
  await tool('mcp__cua_driver__run_steps', 'send', 'run_steps: 1/1 steps ok 1. click ok: Sent, effect not verified: Posted click to pid 56392. observation: no change since s00000001 window_id=1247656 elements=0 Screenshot size: 1568x1465 px')
  mocks.verify.mockClear()
  mocks.verify.mockResolvedValue({ text: '{"complete":false,"reason":"观察文本里没有刘潇"}' })
  await event('turn/end', {})
  // 最后一步 run_steps 同一行里的 observation 也要进入验收观察。
  expect(mocks.verify).toHaveBeenCalledWith(expect.objectContaining({ userPrompt: expect.stringContaining('observation: no change') }))
  expect(mocks.ticket.phase).toBe('done')
  expect(mocks.ticket.result).toContain('核对')
  expect(mocks.ticket.result).toContain('刘潇')
  expect(mocks.ticket.result).not.toContain('已核验：')
})

it('验收未通过（如超时）时仍把界面代理查到的内容作为对话消息发布并口语汇报', async () => {
  await startIslandCua('t', '看看群里在聊什么')
  mocks.ticket.goal = { request: '看看群里在聊什么', criteria: [], topicId: 'topic-1' }
  await mocks.frame({ type: 'session/assistant-stream', sessionId: 'session', live: { text: '群里在聊 **G1n state tuning**，说它很会根据上下文回答。\n\n已核验：G1n state tuning' } } as DshMuxFrame, 'rpc')
  await tool('mcp__cua_driver__click', 'click', 'ok')
  await tool('mcp__cua_driver__get_window_state', 'read', '顾真牛: G1n state tuning后 可以很好根据 context 里的信息进行回答')
  mocks.verify.mockClear()
  mocks.verify.mockRejectedValue(new Error('timeout'))
  const lines: string[] = []
  const unsubscribe = subscribeIslandCuaNarration(line => lines.push(line.text))
  try {
    await event('turn/end', {})
  } finally {
    unsubscribe()
  }
  expect(mocks.ticket.phase).toBe('done')
  expect(mocks.ticket.result).toContain('G1n state tuning')
  expect(lines.some(line => line.includes('G1n state tuning'))).toBe(true)
  expect(lines.at(-1)).not.toContain('**')
  expect(mocks.appendMessage).toHaveBeenCalledWith('topic-1', expect.objectContaining({
    kind: 'chat', text: expect.stringContaining('G1n state tuning'),
  }))
})

it('验收引文与界面文本仅空格差异也算匹配，并汇报代理正文内容', async () => {
  await startIslandCua('t', '看看群里在聊什么')
  mocks.ticket.goal = { request: '看看群里在聊什么', criteria: [], topicId: 'topic-1' }
  await mocks.frame({ type: 'session/assistant-stream', sessionId: 'session', live: { text: '群里在聊 G1n state tuning，说它很会根据上下文回答。\n\n已核验：顾真牛：“G1n state tuning后 可以很好根据 context 里的信息进行回答”。' } } as DshMuxFrame, 'rpc')
  await tool('mcp__cua_driver__get_window_state', 'read', 'window_id=1\n- Text "顾真牛"\n- Text "G1n  state tuning后 可以很好根据  context 里的信息进行回答。"')
  mocks.verify.mockClear()
  mocks.verify.mockResolvedValue({ text: JSON.stringify({
    complete: true, evidenceId: 'read', quote: 'G1n state tuning后 可以很好根据 context 里的信息进行回答。', summary: '已看到群聊内容。',
  }) })
  const lines: string[] = []
  const unsubscribe = subscribeIslandCuaNarration(line => lines.push(line.text))
  try {
    await event('turn/end', {})
  } finally {
    unsubscribe()
  }
  expect(mocks.verify).toHaveBeenCalledTimes(1)
  expect(mocks.verify).toHaveBeenCalledWith(expect.objectContaining({ reasoningEffort: 'off' }))
  expect(mocks.ticket.phase).toBe('done')
  expect(mocks.ticket.result).toContain('群里在聊 G1n state tuning')
  expect(mocks.ticket.result).not.toContain('已核验')
  expect(lines.some(line => line.includes('群里在聊 G1n state tuning'))).toBe(true)
  expect(mocks.appendMessage).toHaveBeenCalledWith('topic-1', expect.objectContaining({ kind: 'chat' }))
})

it('QQ 后台输入不可用会写入该软件的操作档案，本轮改前台并在下次任务注入档案', async () => {
  const qq = { windowId: '0x1096C', title: 'QQ', processName: 'QQ.exe', processId: 17672, className: 'Chrome_WidgetWin_1', rect: { left: 0, top: 0, width: 1923, height: 1633 } }
  mocks.invoke.mockImplementation(async command => command === 'island_list_windows' ? [] : command === 'island_cua_workspace' ? 'C:/island' : qq)
  const lines: string[] = []
  const unsubscribe = subscribeIslandCuaNarration(line => lines.push(line.text))
  try {
    expect(await startIslandCua('t', '看看群里在聊什么')).toBe('started')
    const hint = 'Error: run_steps: step 1 of 1 failed; 0 step(s) ran before it, 0 not run\n 1. type_text ERROR (action): Background delivery is not available for target window class \'Chrome_WidgetWin_1\' on this event kind (text_input). Retry this action with delivery_mode:"foreground";'
    await event('tool/call', { name: 'mcp__cua_driver__run_steps', callId: 'type', arguments: JSON.stringify({ steps: [{ tool: 'type_text', args: { text: 'hi' } }] }) })
    await event('tool/result', { error: 'failed', message: { source: { callId: 'type' }, isError: true, content: [{ type: 'text', text: hint, isError: true }] } })
    expect(mocks.prompt).toHaveBeenCalledWith('session', expect.stringContaining('已记入该软件的操作档案'), { mode: 'steer' })
    // 改前台成功后也记成成功经验
    await event('tool/call', { name: 'mcp__cua_driver__run_steps', callId: 'fg', arguments: JSON.stringify({ steps: [{ tool: 'type_text', args: { text: 'hi', delivery_mode: 'foreground' } }] }) })
    await event('tool/result', { message: { source: { callId: 'fg' }, content: [{ type: 'text', text: 'run_steps: 1/1 steps ok' }] } })
    await mocks.frame({ type: 'session/assistant-stream', sessionId: 'session', live: { text: '已输入文字。' } } as DshMuxFrame, 'rpc')
    await event('turn/end', {})
  } finally {
    unsubscribe()
  }
  expect(lines.some(line => line.includes('已经记进它的操作档案'))).toBe(true)
  const parsed = JSON.parse(storage.getItem('ai00-x:island-cua-app-profiles') ?? '{}') as {
    profiles: Record<string, { processName: string; windowClass: string; lessons: Array<{ key: string; kind: string; text: string; hits: number }>; runs: Array<{ ok: boolean; instruction: string }> }>
  }
  const profile = parsed.profiles['qq.exe|chrome_widgetwin_1']
  expect(profile).toBeTruthy()
  expect(profile.processName).toBe('QQ.exe')
  expect(profile.windowClass).toBe('Chrome_WidgetWin_1')
  expect(profile.lessons.some(item => item.key.includes('text_input') && item.kind === 'capability' && item.text.includes('delivery_mode:"foreground"'))).toBe(true)
  expect(profile.lessons.some(item => item.key === 'foreground-ok:text_input' && item.kind === 'success')).toBe(true)
  expect(profile.runs.at(-1)?.ok).toBe(true)
})

it('新任务任务书按窗口类型注入进化操作档案，直接提示走前台', async () => {
  storage.setItem('ai00-x:island-cua-app-profiles', JSON.stringify({ version: 1, profiles: { 'qq.exe|chrome_widgetwin_1': {
    processName: 'QQ.exe', windowClass: 'Chrome_WidgetWin_1', updatedAt: 1,
    lessons: [{ key: 'delivery:chrome_widgetwin_1:text_input', kind: 'capability', text: '不支持后台 text_input（输入文字）：输入文字请直接 type_text（或 run_steps 对应步骤）传 delivery_mode:"foreground"', hits: 2, updatedAt: 1 }],
    runs: [{ at: 1, ok: true, instruction: '在 QQ 找群', outcome: '已打开群聊' }],
  } } }))
  const qq = { windowId: '0x1096C', title: 'QQ', processName: 'QQ.exe', processId: 17672, className: 'Chrome_WidgetWin_1', rect: { left: 0, top: 0, width: 1923, height: 1633 } }
  mocks.invoke.mockImplementation(async command => command === 'island_list_windows' ? [] : command === 'island_cua_workspace' ? 'C:/island' : qq)
  expect(await startIslandCua('t', '看看群里在聊什么')).toBe('started')
  const briefCall = mocks.prompt.mock.calls.find(call => (call[2] as { requestId?: string } | undefined)?.requestId === 't')
  expect(briefCall).toBeTruthy()
  const brief = String(briefCall![1])
  expect(brief).toContain('软件操作档案（QQ.exe · Chrome_WidgetWin_1')
  expect(brief).toContain('delivery_mode:"foreground"')
  expect(brief).toContain('已确认 2 次')
  expect(brief).toContain('最近操作记录')
})

it('本地已执行写操作后失败也会自动交回远端接管，并在任务书说明本地动作与当前状态', async () => {
  mocks.cuaModel = 'local'
  mocks.models.mockResolvedValue({ groups: [{ models: [{ id: 'ai00s:qwen4-35b-a3b' }] }] })
  const qq = { windowId: '0x1096C', title: 'QQ', processName: 'QQ.exe', processId: 17672, className: 'Chrome_WidgetWin_1', rect: { left: 0, top: 0, width: 1923, height: 1633 } }
  mocks.invoke.mockImplementation(async command => command === 'island_list_windows' ? [] : command === 'island_cua_workspace' ? 'C:/island' : qq)
  expect(await startIslandCua('t', '看看群里在聊什么')).toBe('started')
  expect(mocks.create).toHaveBeenLastCalledWith(expect.anything(), 'island-cua', 'local', expect.anything())
  await tool('mcp__cua_driver__click', 'write', 'ok')
  await event('tool/call', { name: 'mcp__cua_driver__get_window_state', callId: 'bad' })
  await event('tool/result', { error: 'failed', message: { source: { callId: 'bad' }, isError: true, content: [{ type: 'text', text: 'Error: window not found', isError: true }] } })
  await event('turn/end', {})
  expect(mocks.create).toHaveBeenCalledTimes(2)
  expect(mocks.create).toHaveBeenLastCalledWith(expect.anything(), 'island-cua', 'ai00s:qwen4-35b-a3b', expect.anything())
  const takeoverBrief = String(mocks.prompt.mock.calls.at(-1)?.[1] ?? '')
  expect(takeoverBrief).toContain('接管说明')
  expect(takeoverBrief).toContain('本地可能已执行过部分写操作')
  expect(takeoverBrief).toContain('click(元素)')
  const parsed = JSON.parse(storage.getItem('ai00-x:island-cua-app-profiles') ?? '{}') as {
    profiles: Record<string, { localUia?: { attempts: number; ok: number; consecutiveFails?: number } }>
  }
  const profile = parsed.profiles['qq.exe|chrome_widgetwin_1']
  expect(profile.localUia?.attempts).toBe(1)
  expect(profile.localUia?.consecutiveFails).toBe(1)
})

it('验收主模型超时后切换备选模型并验收通过', async () => {
  await startIslandCua('t', '发送 hello 到群聊')
  mocks.verify.mockClear()
  await tool('mcp__cua_driver__get_window_state', 'read', '顾真牛: hello，大家好。')
  mocks.verify
    .mockRejectedValueOnce(new Error('timeout'))
    .mockResolvedValueOnce({ text: JSON.stringify({
      complete: true, evidenceId: 'read', quote: 'hello，大家好。', summary: '已发送。',
    }) })
  await event('turn/end', {})
  expect(mocks.verify).toHaveBeenCalledTimes(2)
  expect(mocks.ticket.phase).toBe('done')
  expect(mocks.ticket.result).toBe('已发送。')
})

it('远端执行完成但验收模型超时：记为软成功弱经验并沉淀查询词与案例', async () => {
  const qq = { windowId: '0x1096C', title: 'QQ', processName: 'QQ.exe', processId: 17672, className: 'Chrome_WidgetWin_1', rect: { left: 0, top: 0, width: 1923, height: 1633 } }
  mocks.invoke.mockImplementation(async command => command === 'island_list_windows' ? [] : command === 'island_cua_workspace' ? 'C:/island' : qq)
  expect(await startIslandCua('t', '看看群里在聊什么')).toBe('started')
  mocks.verify.mockClear()
  mocks.verify.mockRejectedValue(new Error('timeout'))
  await tool('mcp__cua_driver__click', 'write', 'ok')
  await event('tool/call', { name: 'mcp__cua_driver__get_window_state', callId: 'read', arguments: JSON.stringify({ query: '聊天' }) })
  await event('tool/result', { message: { source: { callId: 'read' }, content: [{ type: 'text', text: 'window_id=1\n- Text "聊天内容"' }] } })
  await event('turn/end', {})
  expect(mocks.verify).toHaveBeenCalledTimes(2)
  expect(mocks.ticket.phase).toBe('done')
  expect(String(mocks.ticket.result)).toContain('核对')
  const parsed = JSON.parse(storage.getItem('ai00-x:island-cua-app-profiles') ?? '{}') as {
    profiles: Record<string, {
      remote?: { attempts: number; ok: number; weak?: number }
      cases?: unknown[]
      recipes?: unknown[]
      queryHints?: unknown[]
    }>
  }
  const profile = parsed.profiles['qq.exe|chrome_widgetwin_1']
  expect(profile.remote).toEqual({ attempts: 1, ok: 0, weak: 1 })
  expect(profile.cases?.length).toBeGreaterThan(0)
  expect(profile.recipes?.length).toBeGreaterThan(0)
  expect(profile.queryHints?.length).toBeGreaterThan(0)
})
