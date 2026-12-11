import { describe, expect, it } from 'vitest'
import {
  baiduNavigation, directSearchQuery, navigationUrl, realtimeInfoQuery,
} from './islandDispatchRules'

// 现行入口的确定性规则回放（计划 §3.4/§7.1）。顺序：
// 1) IslandChat.send 先取本地启动/别名/UI 停止路由；
// 2) 无路由时 directSearchQuery 直接构造 search，不经过模型；
// 3) 其余进入 decideIslandRequest：baiduNavigation → 附件 URL →
//    决策缓存 → 模型 → 校验/回退；
// 4) 模型给出 qa/clarify 后，realtimeInfoQuery 可把时效事实改判为 search。
describe('directSearchQuery 显式搜索快路径', () => {
  it('搜索动词取词条', () => {
    expect(directSearchQuery('搜索 今日金价')).toBe('今日金价')
    expect(directSearchQuery('帮我查一下 北京天气')).toBe('北京天气')
  })

  it('材料存在、非网页对象或闲聊长度不足时不走快路径', () => {
    expect(directSearchQuery('搜索 今日金价', true)).toBeUndefined()
    expect(directSearchQuery('搜索 项目进度')).toBeUndefined()
    expect(directSearchQuery('搜索 了')).toBeUndefined()
  })
})

describe('realtimeInfoQuery 时效事实兜底', () => {
  it('事实 + 时间词命中', () => {
    expect(realtimeInfoQuery('今天金价多少')).toBe('今天金价多少')
    expect(realtimeInfoQuery('今天天气怎么样')).toBe('今天天气怎么样')
  })

  it('无关键词或复杂任务不兜底', () => {
    expect(realtimeInfoQuery('伦敦本周的黄金现货每盎司是多少钱？')).toBeUndefined()
    expect(realtimeInfoQuery('帮我做一份金价报告')).toBeUndefined()
  })
})

describe('baiduNavigation 确定性导航', () => {
  it('打开百度', () => {
    expect(baiduNavigation('打开百度')?.url).toBe('https://www.baidu.com/')
  })

  it('在百度搜索保留词条', () => {
    const decision = baiduNavigation('在百度搜索今日金价')
    expect(decision?.kind).toBe('navigate')
    const url = new URL(decision!.url!)
    expect(url.hostname).toBe('www.baidu.com')
    expect(url.searchParams.get('wd')).toBe('今日金价')
  })

  it('「搜索下 X」不把「下」带进词条', () => {
    const decision = baiduNavigation('打开百度，搜索下今日金价。')
    expect(decision?.kind).toBe('navigate')
    expect(new URL(decision!.url!).searchParams.get('wd')).toBe('今日金价')
  })

  it('普通事实查询不触发导航', () => {
    expect(baiduNavigation('帮我查一下北京天气')).toBeUndefined()
  })
})

describe('navigationUrl URL 规范化', () => {
  it('补全协议并过滤非 http(s)', () => {
    expect(navigationUrl('example.com', '')).toBe('https://example.com/')
    expect(navigationUrl('javascript:alert(1)', '')).toBeUndefined()
  })

  it('请求内显式 URL 优先，百度口述回退', () => {
    expect(navigationUrl('', '打开这个网址 https://example.com/a')).toBe('https://example.com/a')
    expect(navigationUrl(undefined, '打开百度')).toBe('https://www.baidu.com/')
  })
})
