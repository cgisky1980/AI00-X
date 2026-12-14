import { imageCommand, runImageCommand } from '../src/tools/island/store/islandImages'
import { invoke } from '@tauri-apps/api/core'
import { beforeEach, describe, expect, it, vi } from 'vitest'
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }))
import { forgetIslandMemories, planIslandForget, memoryCommand, isIslandMemoryWithheld, recallIslandMemories, saveIslandPreference, setIslandMemoryWithheld } from '../src/tools/island/store/islandMemory'
import { previousReceipt, previousReceiptQuery, recallExperience, retainExperience } from '../src/tools/island/store/islandMemory'
import type { IslandTopic } from '../src/tools/island/store/islandTopicStore'
import { buildTurnContext } from '../src/tools/island/store/islandContext'
import { embedMemoryQuery, getAllMemories } from '@/infrastructure/api/aiMemoryApi'

vi.mock('../src/tools/todo/store/todoStore', () => ({ useTodoStore: {} }))
vi.mock('../src/tools/island/store/islandTopicStore', () => ({
  useIslandTopicStore: { getState: () => ({ getTopic: () => undefined }) },
}))
vi.mock('../src/tools/island/store/browserContext', () => ({ readBrowserPage: () => null }))
vi.mock('../src/tools/island/store/islandEmotion', () => ({ stripIslandToolCalls: (s: string) => s }))

const memories = vi.hoisted(() => ({ items: [] as any[] }))
vi.mock('@/infrastructure/api/aiMemoryApi', () => ({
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
  beforeEach(() => { vi.clearAllMocks(); memories.items = []; setIslandMemoryWithheld(false) })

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
    expect(invoke).toHaveBeenCalledTimes(1)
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
    const pending = recallIslandMemories('周报', '')
    setIslandMemoryWithheld(true)
    setIslandMemoryWithheld(false)
    expect(await pending).toEqual([])
  })

  it('真实权重探针分数回放：只补充明显领先的候选，近似并列时拒绝', async () => {
    await saveIslandPreference('截图保存在桌面')
    await saveIslandPreference('导航时避开高速')
    const version = memories.items[0].updated_at
    for (const [first, second, expected] of [[0.538, 0.433, 1], [0.59, 0.58, 0], [0.464, 0.23, 0]]) {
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
