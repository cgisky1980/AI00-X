import { describe, expect, it, vi } from 'vitest'
vi.mock('@/infrastructure/api/service-api/AIApi', () => ({ aiApi: {} }))
vi.mock('@/infrastructure/plugins/workbenchRegistry', () => ({}))
vi.mock('@/agent/orchestrator/delegation', () => ({}))
vi.mock('@/infrastructure/api/aiMemoryApi', () => ({}))
vi.mock('../src/tools/island/store/islandTopicStore', () => ({}))
vi.mock('../src/tools/todo/store/todoStore', () => ({
  useTodoStore: { getState: () => ({ data: { projects: [], tasks: [] } }) },
}))
import { addressesIslandTask, baiduNavigation, fullLaunch, navigationUrl, runIslandTurn, shouldDispatchIslandRequest, validateDecision, type Decision } from '../src/tools/island/store/islandDispatch'
import type { IslandRoute } from '../src/tools/island/store/desktop'
import { buildConversationHistory } from '../src/tools/island/store/islandTopicContext'
import type { IslandTopic } from '../src/tools/island/store/islandTopicStore'
import { stripIslandToolCalls } from '../src/tools/island/store/islandEmotion'

const launch = (label: string): IslandRoute => ({
  kind: 'launch', target: { label, id: label, kind: 'exe', source: 'catalog' },
  candidates: [], requestId: '1', decision: 'exact', latencyMs: 0,
})

describe('灵动岛对话回放', () => {
  it('仅对无需执行步骤的回复补齐缺失的 steps', () => {
    expect(validateDecision({ kind: 'qa' } as Decision, '你好')).toEqual({ kind: 'qa', steps: [] })
    expect(validateDecision({ kind: 'clarify', question: '在哪个网站搜索？' } as Decision, '帮我搜索').steps).toEqual([])
    expect(() => validateDecision({ kind: 'delegate' } as Decision, '写一份报告')).toThrow()
  })
  it('拒绝意图类型、步骤或澄清问题无效的调度回复', () => {
    for (const value of [null, { kind: 'browser', steps: [] }, { kind: 'qa', steps: '聊天' }, { kind: 'clarify', steps: [], question: ' ' }]) {
      expect(() => validateDecision(value as Decision, '帮我搜索')).toThrow()
    }
  })
  it('将口语浏览器搜索交给路由，并清除从聊天接口返回的工具标记', () => {
    expect(shouldDispatchIslandRequest('你可以用浏览器的，你赶紧你自个儿去搜一下。', false)).toBe(true)
    expect(stripIslandToolCalls('等一下。<tool_call>\n{"tool":"browser"}\n</tool_call>')).toBe('等一下。')
    expect(stripIslandToolCalls('<tool_call>{"tool":"browser"')).toBe('')
  })
  const prediction = (label: string, confidence: number) => ({ label, probabilities: { [label]: confidence }, latency_ms: 20 })

  it('默认接话，能接续短追问，且不会因任务选中而把闲聊发送给工作台', () => {
    expect(shouldDispatchIslandRequest('今天有点累，陪我聊会儿', false, prediction('delegate', 0.99))).toBe(false)
    expect(shouldDispatchIslandRequest('你刚才那个建议能展开吗', false)).toBe(false)
    expect(addressesIslandTask('先不聊这个，陪我聊会儿')).toBe(false)
    expect(addressesIslandTask('帮我继续这个任务')).toBe(true)
  })

  it('JEV 可分流隐式操作，但明确的委派、附件和操作不依赖 JEV', () => {
    expect(shouldDispatchIslandRequest('桌面上那个软件', false, prediction('desktop', 0.93))).toBe(true)
    expect(shouldDispatchIslandRequest('桌面上那个软件', false, prediction('desktop', 0.6))).toBe(false)
    expect(shouldDispatchIslandRequest('桌面上那个软件', false, prediction('qa', 0.99))).toBe(false)
    expect(shouldDispatchIslandRequest('把这段整理成周报，交给工作台', false, prediction('qa', 0.99))).toBe(true)
    expect(shouldDispatchIslandRequest('打开浏览器，浏览百度', false)).toBe(true)
    expect(shouldDispatchIslandRequest('这个是什么', true)).toBe(true)
  })

  it('接续历史保留角色和原话，过滤调度进度与失败提示', () => {
    const topic: IslandTopic = {
      id: 'chat', title: '近况', createdAt: 1, updatedAt: 4, summary: '',
      decisions: [], linkedTaskIds: [], linkedSessionIds: [],
      messages: [
        { id: '1', at: 1, role: 'user', kind: 'chat', source: '语音', text: '今天有点累。' },
        { id: '2', at: 2, role: 'assistant', kind: 'progress', source: '系统', text: '正在判断如何处理请求' },
        { id: '3', at: 3, role: 'assistant', kind: 'chat', source: '文字', text: '要不要先休息一会儿？' },
        { id: '4', at: 4, role: 'assistant', kind: 'chat', source: '系统', text: '模型回答失败' },
      ],
    }
    expect(buildConversationHistory(topic)).toEqual([
      { role: 'user', content: '今天有点累。' },
      { role: 'assistant', content: '要不要先休息一会儿？' },
    ])
  })
  it('百度导航允许路由省略地址或协议，未知地址则要求澄清', () => {
    expect(baiduNavigation('打开浏览器，然后访问百度搜索“RWKV”。')?.url).toBe('https://www.baidu.com/s?wd=RWKV')
    expect(baiduNavigation('打开浏览器，浏览百度。')?.url).toBe('https://www.baidu.com/')
    expect(baiduNavigation('不要打开百度')).toBeUndefined()
    expect(navigationUrl(undefined, '打开浏览器，浏览百度。')).toBe('https://www.baidu.com/')
    expect(navigationUrl('www.baidu.com', '访问百度搜索“RWKV”。')).toBe('https://www.baidu.com/')
    expect(navigationUrl(undefined, '打开那个网站')).toBeUndefined()
    expect(navigationUrl('javascript:alert(1)', '打开百度')).toBeUndefined()
  })
  it.each([
    ['打开计算器。', '计算器', true],
    ['请帮我打开计算器。', '计算器', true],
    ['打开浏览器，浏览百度', '浏览器', false],
    ['先打开浏览器，然后再把浏览器导航到百度', '浏览器', false],
    ['打开C盘根目录', '资源管理器', false],
    ['我不要打开计算器，我就和你瞎聊天儿。', '计算器', false],
    ['看一下这个，这个图片文字是什么。', '截图', false],
    ['总结当前网页', '浏览器', false],
  ])('%s', (text, label, expected) => {
    expect(fullLaunch(String(text), launch(String(label)))).toBe(expected)
  })
  it('保留同一语音请求的执行回执', async () => {
    const values = new Map<string, string>()
    vi.stubGlobal('localStorage', { getItem: (key: string) => values.get(key), setItem: (k: string, v: string) => values.set(k, v) })
    vi.stubGlobal('navigator', { locks: { request: (_key: string, f: () => unknown) => f() } })
    try {
      const action = vi.fn(async () => ({ text: '已打开', speak: true, handled: true }))
      await runIslandTurn('voice-1', action)
      expect(await runIslandTurn('voice-1', action)).toEqual(await action.mock.results[0].value)
      expect(action).toHaveBeenCalledTimes(1)
    } finally { vi.unstubAllGlobals() }
  })
})
