import { describe, expect, it, vi } from 'vitest'
vi.mock('@/infrastructure/api/service-api/AIApi', () => ({ aiApi: {} }))
vi.mock('@/infrastructure/plugins/workbenchRegistry', () => ({}))
vi.mock('../src/tools/todo/store/todoStore', () => ({}))
import { baiduNavigation, fullLaunch, navigationUrl, runIslandTurn } from '../src/tools/island/store/islandDispatch'
import type { IslandRoute } from '../src/tools/island/store/desktop'

const launch = (label: string): IslandRoute => ({
  kind: 'launch', target: { label, id: label, kind: 'exe', source: 'catalog' },
  candidates: [], requestId: '1', decision: 'exact', latencyMs: 0,
})

describe('灵动岛对话回放', () => {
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
