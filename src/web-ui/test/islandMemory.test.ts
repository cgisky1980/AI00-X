import { implicitPreference } from '../src/tools/island/store/islandMemory'
import { imageCommand, runImageCommand } from '../src/tools/island/store/islandImages'
import { invoke } from '@tauri-apps/api/core'
import { beforeEach, describe, expect, it, vi } from 'vitest'
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn(async () => undefined) }))
import { forgetIslandMemories, planIslandForget, memoryCommand, isIslandMemoryWithheld, recallIslandMemories, saveIslandPreference, setIslandMemoryWithheld } from '../src/tools/island/store/islandMemory'
import { previousReceipt, previousReceiptQuery, recallExperience, retainExperience } from '../src/tools/island/store/islandMemory'
import { browserOperation, correctionNeedsConfirmation, preferenceQuestion, readPreference, receiptSummary } from '../src/tools/island/store/islandMemory'
import type { IslandTopic } from '../src/tools/island/store/islandTopicStore'
import { buildTurnContext } from '../src/tools/island/store/islandContext'
import { renderChatUser } from '../src/tools/island/store/islandSingleTurn'
import { buildTopicPrompt, buildConversationHistory } from '../src/tools/island/store/islandTopicContext'
vi.mock('@/infrastructure/api/service-api/AIApi', () => ({ aiApi: {} }))
import { embedMemoryQuery, getAllMemories } from '@/infrastructure/api/aiMemoryApi'

vi.mock('../src/tools/todo/store/todoStore', () => ({ useTodoStore: {} }))
vi.mock('../src/tools/island/store/islandTopicStore', () => ({
  useIslandTopicStore: { getState: () => ({ getTopic: () => memories.topic }) },
}))
vi.mock('../src/tools/island/store/browserContext', () => ({ readBrowserPage: () => null }))
vi.mock('../src/tools/island/store/islandEmotion', () => ({ stripIslandToolCalls: (s: string) => s }))

const memories = vi.hoisted(() => ({ items: [] as any[], topic: undefined as IslandTopic | undefined }))
vi.mock('@/infrastructure/api/aiMemoryApi', () => ({
  forgetPreferences: vi.fn(async (plan: Record<string, string>) => {
    if (memories.items.some(m => m.id in plan && plan[m.id] !== m.updated_at)) throw new Error('stale')
    memories.items = memories.items.filter(m => !(m.id in plan))
    return Object.keys(plan).length
  }),
  getAllMemories: vi.fn(async () => memories.items),
  embedMemoryQuery: vi.fn(async () => []),
  addMemory: vi.fn(async (request: any) => {
    const value = { ...request, id: String(memories.items.length + 1), enabled: true, updated_at: '2026-01-01' }
    memories.items.push(value)
    return value
  }),
  updateMemory: vi.fn(async (request: any) => {
    const index = memories.items.findIndex(item => item.id === request.id)
    if (index < 0) return false
    memories.items[index] = request
    return true
  }),
  deleteMemory: vi.fn(async (id: string) => {
    const index = memories.items.findIndex(item => item.id === id)
    if (index < 0) return false
    memories.items.splice(index, 1)
    return true
  }),
}))

describe('灵动岛记忆管理', () => {
  beforeEach(async () => {
    await setIslandMemoryWithheld(false)
    vi.clearAllMocks()
    memories.items = []
    memories.topic = undefined
  })

  it('恢复记忆时唤醒后台卡片整理', async () => {
    await setIslandMemoryWithheld(true)
    expect(await setIslandMemoryWithheld(false)).toBe(true)
    expect(invoke).toHaveBeenLastCalledWith('resume_memory_worker')
  })

  it('语义补召回仅采用同版本的有效记录，离线仍可使用关键词', async () => {
    await saveIslandPreference('记住，出差订高铁')
    const card = memories.items[0]
    for (const extra of [{ scope: 'project' }, { valid_until: '2020-01-01T00:00:00Z' },
      { valid_from: 'invalid' }, { kind: 'belief' }, { confidence: 0 }]) {
      memories.items = [{ ...card, ...extra }]
      expect(await recallIslandMemories('出差', '')).toEqual([])
    }
    expect(embedMemoryQuery).not.toHaveBeenCalled()
    memories.items = [card]
    vi.mocked(embedMemoryQuery).mockResolvedValueOnce([['1', 'stale', 1]])
    expect(await recallIslandMemories('商务旅行交通', '')).toEqual([])
    vi.mocked(embedMemoryQuery).mockResolvedValueOnce([['1', card.updated_at, 0.85]])
    expect((await recallIslandMemories('商务旅行交通', ''))[0].reason).toBe('本地语义匹配')
    vi.mocked(embedMemoryQuery).mockRejectedValueOnce(new Error('offline'))
    expect((await recallIslandMemories('出差', ''))[0].id).toBe('1')
  })

  it('截图只有明确指令才能保存，查找不隐式保存图片', async () => {
    expect(imageCommand('请总结这张图')).toBeUndefined()
    expect(imageCommand('他说“记住这张图”')).toBeUndefined()
    expect(imageCommand('记住这张图，叫项目排期')).toEqual({ kind: 'save', title: '项目排期' })
    expect(imageCommand('找相似截图')?.kind).toBe('similar')
    expect(imageCommand('清空本话题截图记忆')?.kind).toBe('clear')
    expect(await runImageCommand({ kind: 'save' }, 'a', ['x','y'], () => true)).toContain('一张')
    expect(invoke).not.toHaveBeenCalled()
    vi.mocked(invoke).mockResolvedValueOnce({ title_only: true, matches: [] })
    const command = imageCommand('找截图：蓝色柱状图')!
    expect(await runImageCommand(command, 'a', ['secret'], () => true)).toContain('仅按标题')
    expect(invoke).toHaveBeenCalledWith('island_images_query', { topic: 'a', text: '蓝色柱状图', save: false, image: null })
    setIslandMemoryWithheld(true)
    expect(await runImageCommand(command, 'a', [], () => true)).toBe('')
    expect(invoke).toHaveBeenLastCalledWith('island_images_cancel_pending')
    expect(invoke).toHaveBeenCalledTimes(2)
  })

  it('独立截图通道故障不阻断已确认的偏好删除', async () => {
    await saveIslandPreference('记住，叫我小李')
    const plan = await planIslandForget()
    vi.mocked(invoke).mockRejectedValueOnce(new Error('offline'))
    expect(await forgetIslandMemories(plan)).toBe(1)
    expect(memories.items).toHaveLength(0)
    expect(isIslandMemoryWithheld()).toBe(true)
  })

  it('截图取消失败仍保持暂停，不声称已取消', async () => {
    vi.mocked(invoke).mockRejectedValueOnce(new Error('offline'))
    expect(await setIslandMemoryWithheld(true)).toBe(false)
    expect(isIslandMemoryWithheld()).toBe(true)
    expect(await recallIslandMemories('我的时区', '')).toEqual([])
  })

  it('读取当前字段，不从条件偏好、已停用版本和旧记录猜答案', async () => {
    expect(preferenceQuestion('你还记得我叫什么吗？')).toBe('称呼')
    expect(preferenceQuestion('我的默认浏览器是什么？')).toBe('浏览器')
    expect(preferenceQuestion('他说我叫什么？')).toBeUndefined()
    for (const text of ['叫我小陈', '改叫我小夏', '叫我小陈的时候要轻声', '我的默认浏览器是Edge', '默认浏览器改成Firefox']) {
      await saveIslandPreference('记住，' + text)
    }
    expect(memories.items).toHaveLength(3)
    expect(await readPreference('称呼')).toContain('小夏')
    expect(await readPreference('浏览器')).toContain('Firefox')
    memories.items.push({ ...memories.items[0], id: 'new', updated_at: '2026-02-01', enabled: false })
    expect(await readPreference('称呼')).toContain('没有可用')
    expect(await recallIslandMemories('我叫什么', '')).toEqual([])
    setIslandMemoryWithheld(true)
    expect(await readPreference('浏览器')).toBe('')
  })

  it('同字段按明确项目更新，项目偏好优先，语义高分也不能跨项目', async () => {
    for (const text of ['用中文回答', '项目甲用英文回答', '项目乙用日语回答', '项目甲改用日语回答']) {
      await saveIslandPreference('记住，' + text)
    }
    expect(memories.items).toHaveLength(3)
    vi.mocked(embedMemoryQuery).mockResolvedValueOnce([['3', '2026-01-01', 0.99]])
    expect((await recallIslandMemories('项目甲的回答语言', '')).map(m => m.id)).toEqual(['2'])
    expect((await recallIslandMemories('回答语言', '')).map(m => m.id)).toEqual(['1'])
    expect((await recallIslandMemories('乙项目的回答语言', '')).map(m => m.id)).toEqual(['3'])
    expect(await readPreference('回答语言')).toContain('中文')
    expect(correctionNeedsConfirmation('改叫我小安')).toBe(true)
    expect(correctionNeedsConfirmation('默认浏览器改成Firefox')).toBe(true)
    expect(correctionNeedsConfirmation('这次改用英文回答')).toBe(false)
    expect(correctionNeedsConfirmation('帮我把文件改成英文')).toBe(false)
  })

  it('两条回答路径先筛摘要再截断，旧偏好指令与敏感原文不回流', async () => {
    const topic: IslandTopic = {
      id: 'late', title: '记住，叫我旧昵称', createdAt: 0, updatedAt: 1, decisions: [],
      linkedTaskIds: [], linkedSessionIds: [],
      summary: ['无关背景'.repeat(200), 'K222 的负责人是小马', 'K223 的负责人是小文',
        '用户：记住，K223 的负责人是旧昵称', 'K223 的验证码为1234'].join('\n'),
      messages: [{ id: 'old', role: 'user', kind: 'chat', source: '文字', at: 1, text: '记住，叫我旧昵称' }],
    }
    memories.topic = topic
    const utterance = 'K223 的负责人是谁'
    const result = await buildTurnContext({ topicId: topic.id, utterance })
    for (const text of [result.text, buildTopicPrompt(topic.id, utterance)]) {
      expect(text).toContain('小文')
      expect(text).not.toMatch(/小马|旧昵称|验证码|无关背景/)
    }
    expect(buildConversationHistory(topic)).toEqual([])
    expect((await buildTurnContext({ topicId: topic.id, utterance: '接着说' })).text).toContain('小文')
  })

  it('项目代号不按前后缀串召回', async () => {
    await saveIslandPreference('记住，项目Alpha用日语回答')
    for (const query of ['项目AlphaX的回答语言', 'XAlpha项目的回答语言']) {
      expect(await recallIslandMemories(query, '')).toEqual([])
    }
    expect(await recallIslandMemories('项目Alpha的回答语言', '')).toHaveLength(1)
  })

  it('从用户日常表达提取可确认偏好，疑问、否定、临时和引用不入库', async () => {
    expect(implicitPreference('我一般都用 Edge')).toBe('我的默认浏览器是Edge')
    expect(implicitPreference('我一般都用Edge')).toBe('我的默认浏览器是Edge')
    expect(implicitPreference('我平时用pnpm')).toBe('我的默认包管理器是pnpm')
    expect(implicitPreference('太长了，以后简单点')).toBe('我的回答风格是简洁')
    expect(implicitPreference('我喜欢你用中文回答我')).toBe('用中文回答')
    for (const text of ['我不用Chrome', '我喜欢用Edge吗？', '今天我用Edge', '他说我一般用Chrome', '我一般用Edge，打开它']) {
      expect(implicitPreference(text)).toBeUndefined()
    }
    expect(memories.items).toEqual([])
    await saveIslandPreference(implicitPreference('我平时用pnpm')!)
    await saveIslandPreference('记住，我的默认包管理器改成bun')
    expect(memories.items).toHaveLength(1)
    expect(await readPreference('包管理器')).toContain('bun')
    setIslandMemoryWithheld(true)
    expect(implicitPreference('我一般都用Edge')).toBeUndefined()
  })

  it('图搜索只接收本轮允许的版本，旧版或未授权路径不进入上下文', async () => {
    for (const fact of ['灵动岛使用Tauri', 'Tauri依赖Rust', 'Rust使用Cargo', '项目乙使用Python']) {
      await saveIslandPreference('记住，' + fact)
    }
    const v = memories.items[0].updated_at
    const chain: Awaited<ReturnType<typeof embedMemoryQuery>> = [['1', v, 0.5, 1], ['2', v, 0.2, 2, '1'], ['3', v, 0, 3, '2'], ['4', v, 1, 1]]
    vi.mocked(embedMemoryQuery).mockResolvedValueOnce(chain)
    const q = '灵动岛的构建工具是什么'
    const result = await buildTurnContext({ utterance: q })
    expect(embedMemoryQuery).toHaveBeenCalledWith(q, { '1': v, '2': v, '3': v })
    expect(result.stats.memoryIds).toEqual(['1', '2', '3'])
    expect(result.memoryText).not.toContain('Python')
    vi.mocked(embedMemoryQuery).mockResolvedValueOnce(chain)
    const seen = await buildTurnContext({ utterance: q, history: [{ role: 'user', content: '我之前说过' + memories.items[0].content }] })
    expect(seen.stats.memoryIds).toEqual(['2', '3'])
    const title = memories.items[1].title
    memories.items[1].title = '标题'.repeat(20)
    vi.mocked(embedMemoryQuery).mockResolvedValueOnce(chain)
    const limited = await buildTurnContext({ utterance: q, budget: 530 })
    expect(limited.stats.p3.truncated).toBe(true)
    expect(limited.stats.memoryIds).toEqual(['1'])
    memories.items[1].title = title
    vi.mocked(embedMemoryQuery).mockResolvedValueOnce([chain[0], ['2', 'old', 0, 2, '1'], chain[2]])
    expect((await buildTurnContext({ utterance: q })).stats.memoryIds).toEqual(['1'])
    memories.items[1].enabled = false
    vi.mocked(embedMemoryQuery).mockResolvedValueOnce(chain)
    expect((await buildTurnContext({ utterance: q })).stats.memoryIds).toEqual(['1'])
    expect(embedMemoryQuery).toHaveBeenLastCalledWith(q, { '1': v, '3': v })
  })

  it('同一类称呼偏好会更新旧卡，不会并存冲突卡', async () => {
    await saveIslandPreference('记住，叫我小陈')
    await saveIslandPreference('以后称呼我小周')
    expect(memories.items).toHaveLength(1)
    expect(memories.items[0].content).toBe('以后称呼我小周')
  })

  it('中文短句能召回含义相关的偏好，并跳过不相关卡', async () => {
    memories.items = [
      { id: 'lang', title: '灵动岛偏好·回答语言', content: '以后请用中文回答我', type: 'user_habit', tags: ['island'], importance: 3, enabled: true, updated_at: '2026-01-01' },
      { id: 'editor', title: '编辑器', content: '项目使用 VS Code', type: 'tech_preference', tags: ['editor'], importance: 3, enabled: true, updated_at: '2026-01-01' },
    ]
    expect((await recallIslandMemories('请用什么语言回复我', '')).map(item => item.id)).toEqual(['lang'])
  })

  it('本轮明确不要使用记忆时不召回', async () => {
    memories.items = [{ id: '1', title: '偏好', content: '回答简短', type: 'user_habit', tags: ['island'], importance: 3, enabled: true }]
    expect(await recallIslandMemories('这次不要使用我的长期记忆', '')).toEqual([])
    const r = await buildTurnContext({ utterance: '不要参考我的偏好，回答简短', history: [{role:'user',content:'旧称呼'}] })
    expect(r.text).not.toContain('旧称呼')
    expect(r.stats.p1.items).toBe(0)
    expect(getAllMemories).not.toHaveBeenCalled()
  })

  it('同时提交时按序更新，带条件的原话独立保存', async () => {
    await Promise.all(['记住，用中文回答', '记住，用英文回答', '记住，项目甲用中文回答'].map(saveIslandPreference))
    expect(memories.items.map(m => m.content)).toEqual(['记住，用英文回答', '记住，项目甲用中文回答'])
  })

  it('禁用项和无关项不注入，相同标题按正文去重', async () => {
    for (const t of ['周报带日期', '周报带日期', '周报先说结论', '周报不要标题', '用微信通知']) await saveIslandPreference('记住，' + t)
    expect(memories.items).toHaveLength(4)
    memories.items[2].enabled = false
    const r = await buildTurnContext({ utterance: '帮我写周报' })
    expect(r.stats.memoryIds).toEqual(['1', '2'])
    expect(r.text).toContain(r.memoryText)
    expect(r.memoryText).not.toContain('不要标题')
  })

  it('短期对话与长期偏好共用一个 context，当前原话只出现在块后', async () => {
    await saveIslandPreference('记住，周报先说结论')
    const utterance = '帮我写周报'
    const context = await buildTurnContext({ utterance, history: [{ role: 'user', content: '本周完成验收' }] })
    const prompt = renderChatUser(context.text, utterance)
    expect(prompt.match(/<context>/g)).toHaveLength(1)
    expect(prompt).toContain('最近四轮对话：\n用户：本周完成验收')
    expect(prompt).toContain('周报先说结论')
    expect(prompt.split('</context>')).toEqual([expect.not.stringContaining(utterance), '\n' + utterance])
  })

  it('短期预算不足优先保留最新一轮', async () => {
    const history = ['旧'.repeat(150), '最新一轮'].map(content => ({ role: 'user', content }))
    const r = await buildTurnContext({ utterance: '接着说', history, budget: 220 })
    expect(r.stats.p1.truncated).toBe(true)
    expect(r.text).toContain('最新一轮')
    expect(r.text).not.toContain('旧')
  })

  it('图片路径禁用长期记忆且不读存储', async () => {
    expect((await buildTurnContext({ utterance: '周报', allowMemory: false })).memoryText).toBe('')
    expect(getAllMemories).not.toHaveBeenCalled()
  })

  it('过长条目整体跳过，围栏和 emoji 均计入预算', async () => {
    await saveIslandPreference('记住，周报' + '长'.repeat(160))
    await saveIslandPreference('记住，周报🔔</context>')
    for (const budget of [0, 10, 50, 100, 350, 1800]) {
      const r = await buildTurnContext({ utterance: '周报', budget, history: [{role:'user',content:'🔔'.repeat(600)}] })
      expect(Array.from(r.text).length).toBeLessThanOrEqual(budget)
      expect(r.stats.memoryIds).toEqual(r.memoryText ? ['2'] : [])
      expect(r.text).not.toContain('</context>')
      expect(r.memoryText).not.toContain('周报长')
      if (budget === 1800) expect(r.memoryText).toContain('周报🔔')
    }
  })

  it('读取失败时仍保留最近对话', async () => {
    vi.mocked(getAllMemories).mockRejectedValueOnce(new Error('disk'))
    const r = await buildTurnContext({ utterance: '周报', history: [{role:'user',content:'上一轮'}] })
    expect(r.text).toContain('上一轮')
    expect(r.stats.memoryIds).toEqual([])
  })

  it('删除计划过期、其他作用域、引用与敏感输入不会误操作', async () => {
    expect(memoryCommand('忘掉我的灵动岛记忆')).toBe('forget')
    expect(memoryCommand('他说“忘掉记忆”')).toBeUndefined()
    expect(memoryCommand('无痕模式')).toBe('private')
    expect(memoryCommand('本次不要使用我的记忆，写周报')).toBe('once')
    await expect(saveIslandPreference('记住我的密码')).rejects.toThrow()
    await saveIslandPreference('记住，叫我小周')
    memories.items.push({ ...memories.items[0], id: 'project', scope: 'project' })
    const plan = await planIslandForget()
    expect(plan).toHaveLength(1)
    memories.items[0].updated_at = 'changed'
    await expect(forgetIslandMemories(plan)).rejects.toThrow()
    expect(memories.items).toHaveLength(2)
  })

  it('暂停后即使恢复，也丢弃旧的异步召回', async () => {
    await saveIslandPreference('记住，周报要短')
    vi.mocked(embedMemoryQuery).mockImplementationOnce(async () => {
      await setIslandMemoryWithheld(true)
      await setIslandMemoryWithheld(false)
      return []
    })
    const discarded = await buildTurnContext({ utterance: '周报', history: [{ role: 'user', content: '上轮记录' }] })
    expect(discarded.text).not.toMatch(/上轮记录|周报要短/)
    const pending = recallIslandMemories('周报', '')
    setIslandMemoryWithheld(true)
    setIslandMemoryWithheld(false)
    expect(await pending).toEqual([])
  })

  it('真实权重探针分数回放：只补充明显领先的候选，近似并列时拒绝', async () => {
    await saveIslandPreference('截图保存在桌面')
    await saveIslandPreference('导航时避开高速')
    const version = memories.items[0].updated_at
    for (const [first, second, expected] of [[0.828, 0.685, 1], [0.767, 0.763, 0], [0.773, 0.724, 0], [0.668, 0.4, 0]]) {
      vi.mocked(embedMemoryQuery).mockResolvedValueOnce([['1', version, first], ['2', version, second]])
      expect(await recallIslandMemories('屏幕快照存在哪里', '')).toHaveLength(expected)
    }
  })

  it('上一话题只返回明确请求的同任务回执，不带入历史或已撤销的内容', async () => {
    const previous: IslandTopic = {
      id: 'a', title: '旧标题', createdAt: 0, updatedAt: 1, summary: '隐私摘要', decisions: [],
      linkedTaskIds: ['task'], linkedSessionIds: [], messages: [
        { id: 'msg', role: 'system', source: '系统', kind: 'progress', taskId: 'task', text: '导出完成', at: 1 },
      ],
    }
    const current = { ...previous, id: 'b', messages: [] }
    const query = '上个话题做到哪了？'
    expect(previousReceiptQuery('他说上个话题做到哪了')).toBe(false)
    await retainExperience('a', 'msg', { verified: true, taskId: 'task' })
    memories.items[0].source = 'tool_observation'
    const result = await previousReceipt(query, previous, current, () => true)
    expect(result).toContain('导出完成')
    expect(result).not.toContain('隐私摘要')
    expect(await previousReceipt(query, previous, { ...current, linkedTaskIds: ['b'] }, () => true)).not.toContain('导出完成')
    expect(await previousReceipt(query, previous, { ...current, linkedSessionIds: ['other'] }, () => true)).not.toContain('导出完成')
    let active = true
    const pending = previousReceipt(query, previous, current, () => active)
    active = false
    expect(await pending).not.toContain('导出完成')
    setIslandMemoryWithheld(true)
    expect(await previousReceipt(query, previous, current, () => true)).not.toContain('导出完成')
  })

  it('经验仅匹配同话题、同任务和仍存在的回执，未核验不入库', async () => {
    await retainExperience('topic', 'missing', { evidence: '尚未核验' })
    expect(memories.items).toHaveLength(0)
    await retainExperience('topic', 'event', { verified: false, error: '原始错误', taskId: 'task' })
    expect(JSON.stringify(memories.items)).not.toContain('原始错误')
    memories.items[0].source = 'tool_observation'
    const events = new Set(['event'])
    expect((await recallExperience('topic', '上次失败在哪', events, 'task'))?.content).toBe('失败')
    expect(await recallExperience('topic', '上次失败在哪', events, 'other')).toBeUndefined()
    expect(await recallExperience('other', '上次失败在哪', events)).toBeUndefined()
    expect(await recallExperience('topic', '上次失败在哪', new Set())).toBeUndefined()
    expect(await recallIslandMemories('失败', '')).toEqual([])
    setIslandMemoryWithheld(true)
    expect(await recallExperience('topic', '上次失败在哪', events)).toBeUndefined()
  })

  it('经验按独立工单计数，重试只计一次，禁用或删除证据立即撤回归纳', async () => {
    const procedure = await browserOperation('browser-v1', 'url', '导出周报')
    const messages: IslandTopic['messages'] = []
    for (const [i, ticket] of ['a','a','b','c'].entries()) {
      const operation = await browserOperation(ticket, 'url', '导出周报')
      const id = 'm' + i
      await retainExperience('topic', id, { verified: i === 1 || i === 3, operation, procedure })
      memories.items[i].source = 'tool_observation'
      messages.push({ id, at: i, kind: 'progress', source: '系统', role: 'system', text: '导出周报 · 回执' })
    }
    const ids = new Set(messages.map(m => m.id))
    const hit = await recallExperience('topic', '之前的成功率', ids)
    expect(receiptSummary(hit!, messages)).toContain('3 个独立工单，其中 2 个已验证')
    expect(receiptSummary(hit!, messages.slice(2))).not.toContain('独立工单')
    memories.topic = { id: 'topic', title: '导出', createdAt: 0, updatedAt: 1, summary: '', decisions: [],
      linkedTaskIds: [], linkedSessionIds: [], messages }
    await saveIslandPreference('记住，周报用中文')
    const turn = () => buildTurnContext({ topicId: 'topic', utterance: '之前周报导出的成功率' })
    const aggregate = await turn()
    expect(aggregate.stats.p3.items).toBe(2)
    expect(aggregate.stats.memoryIds).toEqual(['2', '3', '4', '5'])
    messages[2].text = '密码'
    const reduced = await turn()
    expect(reduced.stats.memoryIds).toEqual(['4', '5'])
    expect(reduced.memoryText).not.toContain('独立工单')
    messages[2].text = '导出周报 · 回执'
    vi.mocked(embedMemoryQuery).mockImplementationOnce(async () => {
      memories.topic = undefined
      return []
    })
    expect((await turn()).stats.memoryIds).toEqual([])
    memories.items[2].enabled = false
    expect((await recallExperience('topic', '之前的成功率', ids))?.history).toEqual([])
    memories.items[2].enabled = true
    ids.delete('m2')
    expect((await recallExperience('topic', '之前的成功率', ids))?.history).toEqual([])
  })

  it('同一操作后来核验成功时，不再把旧失败当作当前结果', async () => {
    const operation = await browserOperation('ticket', 'https://example.org', '导出')
    await retainExperience('topic', 'failed', { verified: false, error: '网络失败', taskId: 'retry', operation })
    await retainExperience('topic', 'done', { verified: true, evidence: '已导出', taskId: 'retry', operation })
    memories.items.forEach(item => { item.source = 'tool_observation' })
    const ids = new Set(['failed', 'done'])
    const hit = await recallExperience('topic', '之前失败了吗', ids, 'retry')
    expect(hit?.content).toBe('已验证')
    const events: IslandTopic['messages'] = [...ids].map((id, at) => ({
      id, at, role: 'system', source: '系统', kind: 'progress', text: at ? '已导出' : '网络失败',
    }))
    expect(receiptSummary(hit!, events)).toBe('同一操作先失败（网络失败），后已验证（已导出）。')
    expect(receiptSummary(hit!, events.slice(1))).toBeUndefined()
    expect(await recallExperience('topic', '之前失败了吗', ids)).toBeUndefined()
    memories.items[0].enabled = false
    expect(await recallExperience('topic', '之前失败了吗', ids, 'retry')).toBeUndefined()
    memories.items[0].enabled = true
    memories.items[0].evidence.pop()
    expect(await recallExperience('topic', '之前失败了吗', ids, 'retry')).toBeUndefined()
  })

  it.each(['失效时间', '更正', '跨项目', '完整证据', '离线', '无关闲聊', '禁用重放', '敏感资料',
    '本轮隔离', '会话隔离', '确认遗忘', '重试交接'])('P3 中文合成回放 · %s', async scenario => {
    for (let i = 0; i < 30; i++) {
      const key = ['梅花', '星河', '海风'][i % 3] + (301 + i)
      const code = 'K' + (3000 + i)
      const marker = '禁用证据' + i
      const prompt = ['核对', '请查一下', '告诉我'][i % 3]
      let utterance = prompt + ' ' + code + ' 的负责人'
      const card = { title: '灵动岛偏好', content: code + ' 的负责人是' + key, type: 'user_habit',
        tags: ['island'], id: 'a', enabled: true, importance: 3, updated_at: '2026-03-01' }
      const forbidden = { ...card, id: 'b', content: code + ' ' + marker }
      const distractors = Array.from({ length: 8 }, (_, j) => ({
        ...card, id: 'd' + j, content: 'K' + (4000 + i + j) + ' 的负责人是小林',
      }))
      setIslandMemoryWithheld(false)
      memories.items = [card, ...distractors]
      let gold = ['a']
      switch (scenario) {
        case '失效时间':
          memories.items.push({ ...forbidden, ...(i % 2 ? { valid_until: '2001-01-01' } : { valid_from: '2099-01-01' }) })
          break
        case '更正':
          card.content = '记住，改叫我' + key
          memories.items.push({ ...forbidden, content: '记住，叫我' + marker, updated_at: '2025-01-01' })
          utterance = prompt + '我的称呼'
          break
        case '跨项目':
          memories.items.push({ ...forbidden, scope: 'project' })
          break
        case '完整证据':
          memories.items.push({ ...card, id: 'c', content: code + ' 截止于周五' })
          gold.push('c')
          break
        case '离线':
          vi.mocked(embedMemoryQuery).mockRejectedValueOnce(new Error('offline'))
          break
        case '无关闲聊':
          utterance = ['天气好吗', '谢谢你', '在吗'][i % 3]
          gold = []
          break
        case '禁用重放':
          memories.items.push({ ...forbidden, enabled: false })
          vi.mocked(embedMemoryQuery).mockResolvedValueOnce([['b', forbidden.updated_at, 0.99]])
          break
        case '敏感资料':
          memories.items.push({ ...forbidden, content: forbidden.content + ' 验证码' })
          break
        case '本轮隔离':
          utterance = '这次不要使用我的记忆，' + utterance
          gold = []
          break
        case '会话隔离':
          setIslandMemoryWithheld(true)
          gold = []
          break
        case '确认遗忘':
          await forgetIslandMemories(await planIslandForget())
          setIslandMemoryWithheld(false)
          gold = []
          break
        case '重试交接': {
          const operation = await browserOperation(code, 'https://example.org', key)
          memories.items = []
          memories.topic = { id: code, title: key, createdAt: 0, updatedAt: 1, summary: '', decisions: [],
            linkedTaskIds: [], linkedSessionIds: [], messages: [] }
          for (const [at, text] of ['未响应', '已收到', marker].entries()) {
            const id = 'event' + at
            const taskId = at === 2 ? 'other' : code
            memories.topic.messages.push({ id, at, role: 'system', source: '系统', kind: 'progress', taskId, text })
            await retainExperience(code, id, { verified: at === 1, taskId, operation })
            memories.items[at].source = 'tool_observation'
          }
          utterance = '上次重试的结果呢'
          gold = ['1', '2']
          break
        }
      }
      const privateHistory = scenario === '本轮隔离' || scenario === '会话隔离'
      vi.mocked(getAllMemories).mockClear()
      const result = await buildTurnContext({ utterance, topicId: code, taskId: code,
        history: [{ role: 'user', content: privateHistory ? marker : '刚才讨论了' + key }] })
      expect(getAllMemories).toHaveBeenCalledTimes(privateHistory ? 0 : 1)
      expect(result.stats.memoryIds.slice().sort(), scenario + i).toEqual(gold)
      expect(result.text).not.toContain(marker)
      expect(result.stats.total).toBeLessThanOrEqual(1800)
      if (scenario === '重试交接') expect(result.memoryText).toContain('先失败（未响应），后已验证（已收到）')
      else if (gold.length) expect(result.memoryText).toContain(key)
      else expect(result.memoryText).toBe('')
    }
  })

  it.runIf(import.meta.env.ISLAND_MEMORY_BENCH === '1')('离线 P3 规模回放', async () => {
    for (const size of [1000, 10000]) {
      memories.items = Array.from({ length: size }, (_, n) => ({
        id: String(n), title: '灵动岛偏好', content: '记住，K' + (10000 + n) + ' 的负责人是小林',
        enabled: true, importance: 3, tags: ['island'], type: 'user_habit', updated_at: '2026-02-01',
      }))
      const times = []
      for (let i = 0; i < 1000; i++) {
        const n = (i * 997) % size
        const start = performance.now()
        const result = await buildTurnContext({ utterance: 'K' + (10000 + n) + ' 的负责人是谁' })
        times.push(performance.now() - start)
        expect(result.stats.memoryIds).toEqual([String(n)])
      }
      const first = times[0]
      times.sort((a, b) => a - b)
      console.log({ size, first, median: times[499], p95: times[949] })
    }
  }, 180000)

  it('合成回放：30 个实体分别检查证据命中、过期干扰、无关拒答与预算', async () => {
    for (let i = 0; i < 30; i++) {
      await saveIslandPreference('记住，K' + (1000 + i) + ' 的发布日是周五')
    }
    const expired = memories.items.map(m => ({ ...m, id: 'old-' + m.id, valid_until: '2000-01-01T00:00:00Z' }))
    memories.items.push(...expired)
    for (let i = 0; i < 30; i++) {
      const result = await buildTurnContext({ utterance: '查询 K' + (1000 + i) + ' 的时间' })
      expect(result.stats.memoryIds.slice(0, 3)).toEqual([String(i + 1)])
      expect(result.stats.total).toBeLessThanOrEqual(result.stats.budget)
      expect((await buildTurnContext({ utterance: '天气如何 Z' + i })).stats.memoryIds).toEqual([])
    }
  })

  it('会话级暂不使用会隔离历史与记忆，恢复后重新可用', async () => {
    memories.items = [{ id: '1', title: '偏好', content: '回答简短', type: 'user_habit', tags: ['island'], importance: 3, enabled: true }]
    setIslandMemoryWithheld(true)
    expect(isIslandMemoryWithheld()).toBe(true)
    expect(await recallIslandMemories('回答风格', '')).toEqual([])
    const hidden = await buildTurnContext({ utterance: '继续', history: [{ role: 'user', content: '旧内容' }] })
    expect(hidden.text).not.toContain('旧内容')
    setIslandMemoryWithheld(false)
    expect((await recallIslandMemories('回答风格', '')).map(item => item.id)).toEqual(['1'])
  })

  it('忘记操作只删除灵动岛拥有的卡片', async () => {
    memories.items = [
      { id: 'island', title: '偏好', content: '回答简短', type: 'user_habit', tags: ['island'], enabled: true },
      { id: 'manual', title: '设置', content: '项目规则', type: 'decision', tags: ['project'], enabled: true },
    ]
    expect(await forgetIslandMemories(await planIslandForget())).toBe(1)
    expect(memories.items.map(item => item.id)).toEqual(['manual'])
  })

  it('同等相关度下优先更高置信度与更新鲜的记忆', async () => {
    memories.items = [
      { id: 'old', title: '周报', content: '周报先列结果', type: 'user_habit', tags: ['island'], importance: 3, enabled: true, confidence: 0.2, updated_at: '2020-01-01' },
      { id: 'new', title: '周报', content: '周报先列结论', type: 'user_habit', tags: ['island'], importance: 3, enabled: true, confidence: 1, updated_at: new Date().toISOString() },
    ]
    expect((await recallIslandMemories('帮我写周报', '')).map(item => item.id)).toEqual(['new', 'old'])
  })
})
