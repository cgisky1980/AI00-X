import { describe, expect, it } from 'vitest'
import {
  baiduNavigation, deterministicIntentGuard, directSearchQuery, historyNavigationUrl, navigationUrl, realtimeInfoQuery,
  allowChatSearch, clarificationSlot, resolveJevDecision, type TextIntent,
} from './islandDispatchRules'

describe('resolveJevDecision 语义调度', () => {
  const task = { id: 'active', title: '季度报告' }
  const base = { text: '制作一份活动策划书', tasks: [task], legacyThreshold: 0.5, hasMaterials: false }
  const guess: TextIntent = {
    head: 'route-v1', label: 'workbench', probabilities: { workbench: 0.95 }, latency_ms: 50,
    sub_label: 'delegate', sub_probabilities: { delegate: 0.93 },
  }

  it('没有模型时不凭文字触发操作', () => {
    expect(resolveJevDecision({ ...base, text: '怎么打开无痕模式？' }).reason).toBe('unavailable')
    expect(resolveJevDecision(base)).toMatchObject({ hint: 'qa', reason: 'unavailable' })
  })

  it('仅在两层都可信时接受新建委托', () => {
    expect(resolveJevDecision({ ...base, guess }).hint).toBe('delegate')
    for (const overrides of [
      { sub_label: undefined }, { sub_label: 'unknown' }, { sub_probabilities: undefined },
      { sub_probabilities: { delegate: 0.84 } }, { sub_probabilities: { delegate: Number.NaN } },
      { probabilities: { workbench: 0.51 } },
    ]) {
      expect(resolveJevDecision({ ...base, guess: { ...guess, ...overrides } }).hint).toBe('clarify')
    }
  })

  it('旧九分类头的低置信续办不会自动绑定任务', () => {
    const legacy = { ...base, guess: { label: 'followup', latency_ms: 1, probabilities: { followup: 0.74 } } }
    expect(resolveJevDecision(legacy).hint).toBe('clarify')
    expect(resolveJevDecision({ ...legacy, guess: { ...legacy.guess, probabilities: { followup: 0.76 } } }).hint).toBe('followup')
  })

  it('续办仅绑定唯一目标，关联失效、无匹配或多目标时追问', () => {
    const input = { ...base, guess: { ...guess, legacy_probabilities: { followup: 0.96 } }, text: '继续补充结论' }
    expect(resolveJevDecision(input)).toMatchObject({ hint: 'followup', taskId: task.id })
    expect(resolveJevDecision({ ...input, linkedTaskIds: ['obsolete'] }).hint).toBe('clarify')
    expect(resolveJevDecision({ ...input, tasks: [] }).hint).toBe('clarify')
    const tasks = [task, { id: 'second', title: '年终总结' }]
    expect(resolveJevDecision({ ...input, tasks }).hint).toBe('clarify')
    expect(resolveJevDecision({ ...input, tasks, linkedTaskIds: ['second'] }).taskId).toBe('second')
  })

  it.each(['继续之前的任务是什么意思？', 'Do not resume the task.', '前の作業は続けないで', '打开百度', '搜索今日金价', '现在天气怎么样', '打开 https://example.org'])('模型判为聊天时不按字面执行 %s', text => {
    const chat = { ...guess, label: 'chat', probabilities: { chat: 0.99 } }
    expect(resolveJevDecision({ ...base, text, guess: chat }).hint).toBe('qa')
  })

  it('无法按任务标题或关键词消除歧义', () => {
    const tasks = [task, { id: 'b', title: '月报' }]
    const input = { ...base, tasks, text: '继续季度报告', guess: { ...guess, legacy_probabilities: { followup: 0.99 } } }
    expect(resolveJevDecision(input).hint).toBe('clarify')
    expect(resolveJevDecision({ ...input, guess: { ...input.guess, sub_label: undefined } }).hint).toBe('clarify')
  })

  it('续办独立于新建头，主路由不足、查询和缺参仍分别保护', () => {
    const resume = { ...guess, sub_label: undefined, legacy_probabilities: { followup: 0.92 } }
    const decide = (patch: Partial<TextIntent>) => resolveJevDecision({ ...base, linkedTaskIds: [task.id], guess: { ...resume, ...patch } })
    expect(decide({})).toMatchObject({ hint: 'followup', taskId: task.id })
    expect(decide({ probabilities: { workbench: 0.6 } }).hint).toBe('clarify')
    expect(decide({ sub_label: 'tasks', sub_probabilities: { tasks: 0.97 } }).hint).toBe('tasks')
    expect(decide({ completeness: { label: 'missing', confidence: 0.96, probabilities: { missing: 0.96 } } }).hint).toBe('clarify')
  })

  it('新增头识别隐式续办和信息缺失', () => {
    const continuation = { label: 'followup', confidence: 0.9, probabilities: { followup: 0.9 } }
    const completeness = { label: 'missing', confidence: 0.8, probabilities: { missing: 0.8 } }
    expect(resolveJevDecision({ ...base, text: '再加一页结论', guess: { ...guess, continuation } }).taskId).toBe(task.id)
    expect(resolveJevDecision({ ...base, text: '把那个改一下', guess: { ...guess, completeness } }).hint).toBe('clarify')
  })
})

describe('版本化语义头', () => {
  const dimension = (label: string, confidence = 0.96, labels = ['qa', 'search', 'desktop', 'navigate',
    'delegate', 'projects', 'tasks', 'followup', 'clarify', 'cancel']) => ({
    label, confidence,
    probabilities: Object.fromEntries(labels.map(k => [k, k === label ? confidence : (1 - confidence) / (labels.length - 1)])),
  })
  const continuation = (label: string) => dimension(label, 0.96, ['new', 'followup'])
  const completeness = (label: string) => dimension(label, 0.96, ['complete', 'missing'])
  const task = { id: 't1', title: '周报' }
  const base = {
    text: '这个词怎么解释', hasMaterials: false, legacyThreshold: 0.5, locale: 'zh-CN',
    tasks: [task], linkedTaskIds: [task.id],
  }
  const guess: TextIntent = {
    label: 'chat', head: 'route-v1', probabilities: { chat: 0.94, tool: 0.02, workbench: 0.02, action: 0.02 }, latency_ms: 32,
    feature_version: 'spec-base-seedq', semantic: dimension('followup'),
    lookup: dimension('search', 0.99, ['local', 'search']),
    continuation: continuation('followup'), completeness: completeness('complete'),
  }
  const create = {
    ...guess, continuation: continuation('new'), semantic: dimension('delegate'),
    sub_label: 'delegate', sub_probabilities: { delegate: 0.94, projects: 0.04, tasks: 0.02 },
  }
  const decide = (patch: Partial<TextIntent>) => resolveJevDecision({ ...base, guess: { ...guess, ...patch } })

  it('纯语义修改仍需真实且唯一的关联目标', () => {
    expect(decide({})).toMatchObject({ hint: 'followup', taskId: task.id })
    expect(resolveJevDecision({ ...base, guess, linkedTaskIds: [] }).hint).toBe('clarify')
    expect(resolveJevDecision({ ...base, guess, tasks: [task, { ...task, id: 't2' }], linkedTaskIds: ['t1', 't2'] }).hint).toBe('clarify')
    expect(decide({ continuation: continuation('new') }).hint).toBe('clarify')
    expect(decide({ completeness: completeness('missing') }).hint).toBe('clarify')
    expect(decide({ semantic: dimension('followup', 0.57) }).hint).toBe('clarify')
  })

  it('只有唯一有效关联与两个续办判断才能补齐省略的任务对象', () => {
    const edit = { ...guess, completeness: dimension('complete', 0.55, ['complete', 'missing']) }
    expect(decide(edit)).toMatchObject({ hint: 'followup', taskId: task.id })
    for (const linkedTaskIds of [undefined, [], ['gone'], ['t1', 't2']]) {
      expect(resolveJevDecision({ ...base, linkedTaskIds, guess: edit }).hint).toBe('clarify')
    }
    expect(decide({ ...edit, continuation: dimension('followup', 0.6, ['new', 'followup']) }).hint).toBe('clarify')
    expect(decide({ ...edit, semantic: dimension('followup', 0.76) }).hint).toBe('clarify')
    expect(decide({ completeness: dimension('complete', 0.5, ['complete', 'missing']) }).hint).toBe('clarify')
    expect(decide({ completeness: dimension('missing', 0.51, ['complete', 'missing']) }).hint).toBe('clarify')
    expect(decide({ ...create, completeness: edit.completeness }).hint).toBe('clarify')
  })

  it('语义新建仍须二级确认，故障和维度冲突均拒绝写入', () => {
    expect(decide(create).hint).toBe('delegate')
    for (const broken of [
      { head: 'legacy-v1' }, { sub_label: undefined }, { sub_probabilities: { delegate: 0.56 } },
      { continuation: undefined }, { completeness: undefined }, { completeness: completeness('missing') },
      { continuation: continuation('followup') }, { semantic: dimension('delegate', 0.49) },
      { semantic: { label: 'delegate', confidence: 1, probabilities: { delegate: 1 } } },
      { continuation: { label: 'new', confidence: 0.7, probabilities: { new: 0.7, followup: 0.6 } } },
      { probabilities: { chat: 0.94, action: -0.02, tool: 0.04, workbench: 0.04 } },
      { semantic: undefined, model_version: 'broken' },
      { semantic: dimension('delegate', Number.NaN) }, { feature_version: 'wrong' },
    ]) expect(decide({ ...create, ...broken }).hint).toMatch(/^(qa|clarify)$/)
  })

  it('低置信度主路由回退后，旧分类、中文语义、完整性和工作台头必须同时确认', () => {
    const labels = ['qa', 'desktop', 'navigate', 'delegate', 'followup', 'projects', 'tasks', 'clarify']
    const legacy = { ...create, head: 'legacy-v1', ...dimension('delegate', 0.95, labels) }
    expect(decide(legacy).hint).toBe('delegate')
    expect(decide({ ...legacy, sub_label: undefined }).hint).toBe('clarify')
    expect(decide({ ...legacy, ...dimension('delegate', 0.60, labels) }).hint).toBe('clarify')
    expect(decide({ ...legacy, ...dimension('desktop', 0.99, labels) }).hint).toBe('clarify')
  })

  it('追问按缺失的参数分流，不会让用户选择不存在的任务', () => {
    const semantic = dimension('clarify', 0.8)
    const slot = (label: string, tasks: number) => clarificationSlot({ ...guess, label, semantic }, tasks, false)
    semantic.probabilities.search = 0.1
    expect(slot('tool', 0)).toBe('search')
    semantic.probabilities.navigate = 0.15
    expect(slot('action', 0)).toBe('navigate')
    semantic.probabilities.followup = 0.18
    expect(slot('workbench', 2)).toBe('followup')
    expect(slot('workbench', 0)).toBe('file')
    expect(clarificationSlot(undefined, 0, true)).toBe('file')
    expect(clarificationSlot(undefined, 2, true)).toBe('followup')
  })

  it('本轮已有语义结论、分类失败或带本地材料时，chat state 无权自行联网', () => {
    const legacy = { ...guess, semantic: undefined, feature_version: undefined }
    expect(allowChatSearch(legacy, false)).toBe(true)
    expect(allowChatSearch(undefined, false)).toBe(false)
    expect(allowChatSearch(guess, false)).toBe(false)
    expect(allowChatSearch(legacy, true)).toBe(false)
    expect(allowChatSearch({ ...legacy, model_version: 'missing-head' }, false)).toBe(false)
    for (const label of ['search', 'desktop']) {
      expect(resolveJevDecision({ ...base, hasMaterials: true,
        guess: { ...guess, semantic: dimension(label) } }).hint).toBe('qa')
    }
  })

  it('自然语言原文不能触发工具，中文辅助头不参与外语回退', () => {
    expect(resolveJevDecision({ ...base, text: '帮我搜搜', guess: { ...guess, semantic: dimension('qa') } }).hint).toBe('qa')
    expect(decide({ semantic: dimension('search', 0.51) }).hint).toBe('qa')
    expect(decide({ semantic: dimension('search', 0.89) }).hint).toBe('qa')
    expect(decide({ semantic: dimension('search', 0.90) }).hint).toBe('search')
    expect(decide({ semantic: dimension('search'), completeness: dimension('missing', 0.55, ['complete', 'missing']) }).hint).toBe('clarify')
    expect(decide({ semantic: dimension('search') }).hint).toBe('search')
    expect(decide({ semantic: dimension('projects') }).hint).toBe('projects')
    const fallback = { ...guess, continuation: undefined, completeness: undefined }
    expect(resolveJevDecision({ ...base, locale: 'en-US', guess: fallback }).hint).toBe('followup')
    expect(resolveJevDecision({ ...base, locale: 'zh_TW', guess: fallback }).hint).toBe('clarify')
    expect(resolveJevDecision({ ...base, locale: undefined, guess: fallback }).hint).toBe('clarify')
  })

  it('独立外联证据只能否决，缺头、损坏、冲突与低置信度时不发搜索', () => {
    const semantic = dimension('search', 0.99)
    for (const lookup of [undefined, dimension('local', 0.99, ['local', 'search']),
      dimension('search', 0.94, ['local', 'search']), dimension('search', 0.99, ['qa', 'search'])]) {
      expect(decide({ semantic, lookup }).hint).toBe('qa')
    }
    expect(decide({ semantic, completeness: undefined }).hint).toBe('qa')
    expect(decide({ semantic: dimension('qa') }).hint).toBe('qa')
    expect(resolveJevDecision({ ...base, locale: 'en-US', guess: { ...guess, semantic, lookup: undefined } }).hint).toBe('search')
  })

  it('取消只处理本话题有待补充参数的请求', () => {
    const cancel = { ...guess, semantic: dimension('cancel') }
    expect(resolveJevDecision({ ...base, guess: cancel, pending: 'navigate' }).hint).toBe('cancel')
    expect(resolveJevDecision({ ...base, guess: cancel }).hint).toBe('qa')
  })
})

describe('deterministicIntentGuard 意图守卫', () => {
  it('知识问句不被词面拉去操作类', () => {
    expect(deterministicIntentGuard('怎么打开浏览器的无痕模式？')?.label).toBe('qa')
    expect(deterministicIntentGuard('Windows 怎么查看虚拟桌面？')?.label).toBe('qa')
    expect(deterministicIntentGuard('数据迁移项目通常有哪些阶段？')?.label).toBe('qa')
    expect(deterministicIntentGuard('状态写“待批准”一般是什么意思？')?.label).toBe('qa')
    expect(deterministicIntentGuard('我们应该用什么标准来判断项目有没有延期？')?.label).toBe('qa')
    expect(deterministicIntentGuard('帮我总结一下这段话：周会改到周四。')?.label).toBe('qa')
    expect(deterministicIntentGuard('给我一个 Markdown 表格的最小示例。')?.label).toBe('qa')
    expect(deterministicIntentGuard('复制文件和移动文件，实际差在哪？')?.label).toBe('qa')
    expect(deterministicIntentGuard('为什么不要在同一个任务上同时改两个版本？')?.label).toBe('qa')
    expect(deterministicIntentGuard('打开一个网页会消耗多少流量？')?.label).toBe('qa')
    expect(deterministicIntentGuard('你能解释一下签名链接多久会失效吗？')?.label).toBe('qa')
    expect(deterministicIntentGuard('帮我查一下为什么打不开这个网页')).toBeUndefined()
  })

  it('项目/任务/委托实体查询改判到对应快路径', () => {
    expect(deterministicIntentGuard('“对外发布”项目下还没完成的任务')?.label).toBe('tasks')
    expect(deterministicIntentGuard('官网改版下面现在有几项任务？')?.label).toBe('tasks')
    expect(deterministicIntentGuard('显示所有进行中的委托。')?.label).toBe('tasks')
    expect(deterministicIntentGuard('找找有没有名叫“合同审阅”的委托。')?.label).toBe('tasks')
    expect(deterministicIntentGuard('拉一下所有项目的名称和简介。')?.label).toBe('projects')
    expect(deterministicIntentGuard('现在一共有几个项目？')?.label).toBe('projects')
    expect(deterministicIntentGuard('工作台里有没有叫数据迁移的项目？')?.label).toBe('projects')
    expect(deterministicIntentGuard('看看新官网这个项目。')).toBeUndefined()
  })

  it('任务状态/位置与桌面文件操作改判', () => {
    expect(deterministicIntentGuard('昨天那项接着做了吗？')?.label).toBe('tasks')
    expect(deterministicIntentGuard('我刚刚批过的那项在哪里？')?.label).toBe('tasks')
    expect(deterministicIntentGuard('去下载文件夹，把选中的文件改名为样张。')?.label).toBe('desktop')
    expect(deterministicIntentGuard('把最近下载的测试文件复制到桌面。')?.label).toBe('desktop')
    expect(deterministicIntentGuard('把这个任务的交付格式换成 Markdown。')?.label).toBe('followup')
    expect(deterministicIntentGuard('帮我把昨天的入职清单加一栏“负责人”。')?.label).toBe('followup')
    expect(deterministicIntentGuard('把原有的培训海报改成双色版。')?.label).toBe('followup')
    expect(deterministicIntentGuard('把图片改成黑白。', true)).toBeUndefined()
  })
})

describe('historyNavigationUrl 历史链接召回', () => {
  it('指代网址时取历史里最近的链接', () => {
    expect(historyNavigationUrl('回到刚才说的那个网址。', [
      { role: 'assistant', content: '旧地址 https://old.example.com/a' },
      { role: 'assistant', content: '资料入口是 https://example.org/resources' },
    ])).toBe('https://example.org/resources')
  })

  it('没有指代或历史里没有链接时不召回', () => {
    expect(historyNavigationUrl('今天天气怎么样', [{ role: 'assistant', content: 'https://example.com' }])).toBeUndefined()
    expect(historyNavigationUrl('打开那个内部网站。', [])).toBeUndefined()
  })
})

describe('deterministicIntentGuard 边界', () => {
  it('真实操作、带材料识图与生成请求不拦', () => {
    expect(deterministicIntentGuard('打开百度')).toBeUndefined()
    expect(deterministicIntentGuard('帮我查一下北京天气')).toBeUndefined()
    expect(deterministicIntentGuard('把当前窗口移到第二块屏幕。')).toBeUndefined()
    expect(deterministicIntentGuard('帮我读一下这张截图。')).toBeUndefined()
    expect(deterministicIntentGuard('这张截图里显示的错误码是什么？', true)).toBeUndefined()
    expect(deterministicIntentGuard('新建委托：做一份家用 NAS 选型报告。')).toBeUndefined()
    expect(deterministicIntentGuard('延续上回的门店调研委托，增加华东区。')).toBeUndefined()
    expect(deterministicIntentGuard('沿用这个项目里的市场分析任务，把竞品的价格再核一遍。')).toBeUndefined()
    expect(deterministicIntentGuard('项目有哪些风险？')).toBeUndefined()
  })
})

// 历史入口的确定性规则回放，不参与当前 JEV 调度。原顺序：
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

  it('只接受请求中的显式 URL', () => {
    expect(navigationUrl('', '打开这个网址 https://example.com/a')).toBe('https://example.com/a')
    expect(navigationUrl(undefined, '打开百度')).toBeUndefined()
  })
})
