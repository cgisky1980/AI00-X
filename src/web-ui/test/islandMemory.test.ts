import { beforeEach, describe, expect, it, vi } from 'vitest'
import { forgetIslandMemories, isIslandMemoryWithheld, recallIslandMemories, saveIslandPreference, setIslandMemoryWithheld } from '../src/tools/island/store/islandMemory'
import { buildTurnContext } from '../src/tools/island/store/islandContext'
import { getAllMemories } from '@/infrastructure/api/aiMemoryApi'

vi.mock('../src/tools/todo/store/todoStore', () => ({ useTodoStore: {} }))
vi.mock('../src/tools/island/store/islandTopicStore', () => ({
  useIslandTopicStore: { getState: () => ({ getTopic: () => undefined }) },
}))
vi.mock('../src/tools/island/store/browserContext', () => ({ readBrowserPage: () => null }))
vi.mock('../src/tools/island/store/islandEmotion', () => ({ stripIslandToolCalls: (s: string) => s }))

const memories = vi.hoisted(() => ({ items: [] as any[] }))
vi.mock('@/infrastructure/api/aiMemoryApi', () => ({
  getAllMemories: vi.fn(async () => memories.items),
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
    expect(await forgetIslandMemories()).toBe(1)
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
