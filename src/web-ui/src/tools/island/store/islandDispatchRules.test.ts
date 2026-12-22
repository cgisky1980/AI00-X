import { describe, expect, it } from 'vitest'
import {
  allowChatSearch, clarificationSlot, cuaHeadsHint, islandEngineModel, isKnowledgeQuestion, isLocalEngineModel, matchWindowsByMention, mentionMatchesApp, mentionedAppLabel, navigationUrl, pickBestWindow, resolveJevDecision, windowAttachmentKind, type TextIntent,
} from './islandDispatchRules'
import {
  GENERIC_INSPECT_COMMAND, commandSemantics, findWindowCliApp, formatWindowCliNote, genericInspectApp, inferWindowCliIntent, isGenericInspectApp, isGroundedInspectOnly, isWindowCliControlInstruction, pickWindowCliCommand, profileWindowScope, syncWindowCliOverrides,
} from './windowCliCatalog'

describe('resolveJevDecision 只认模型证据', () => {
  const base = { text: '怎么打开浏览器的无痕模式？', tasks: [], hasMaterials: false }

  it('没有模型证据时不按字面猜意图，交给决策模型', () => {
    expect(resolveJevDecision(base)).toMatchObject({ hint: 'model', reason: 'unavailable' })
  })

  it('只有旧分类头、没有语义头时同样交给决策模型', () => {
    const legacy: TextIntent = { label: 'followup', probabilities: { followup: 0.96 }, latency_ms: 3 }
    expect(resolveJevDecision({ ...base, guess: legacy })).toMatchObject({ hint: 'model', reason: 'missing-semantic' })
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
    text: '这个词怎么解释', hasMaterials: false, locale: 'zh-CN',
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
      { semantic: dimension('delegate', Number.NaN) }, { feature_version: 'wrong' },
      // 头损坏只能降级为 qa/clarify 或交给决策模型，绝不生成动作。
    ]) expect(decide({ ...create, ...broken }).hint).toMatch(/^(qa|clarify|model)$/)
    // 语义头缺失/损坏时不猜意图，交给决策模型。
    expect(decide({ ...create, semantic: undefined, model_version: 'broken' }).hint).toBe('model')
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

  it('窗口附件在场时界面操作保留 desktop，且动作/委托统一收口为 desktop', () => {
    expect(resolveJevDecision({
      ...base, hasMaterials: true, windowAttachment: true,
      guess: { ...guess, semantic: dimension('desktop') },
    }).hint).toBe('desktop')
    // 其它材料（截图/选区/文件）仍按本地材料降级问答，不受窗口附件规则影响。
    expect(resolveJevDecision({
      ...base, hasMaterials: true, windowAttachment: false,
      guess: { ...guess, semantic: dimension('desktop') },
    }).hint).toBe('qa')
    expect(windowAttachmentKind('desktop', true)).toBe('desktop')
    expect(windowAttachmentKind('delegate', true)).toBe('desktop')
    expect(windowAttachmentKind('qa', true)).toBe('qa')
    expect(windowAttachmentKind('search', true)).toBe('search')
    expect(windowAttachmentKind('delegate', false)).toBe('delegate')
  })

  it('界面代理会话模型：网关别名跟随主模型，真实引擎引用原样保留', () => {
    expect(islandEngineModel(null)).toBeUndefined()
    expect(islandEngineModel('')).toBeUndefined()
    for (const alias of ['fast', 'primary', 'auto', 'ai00-auto', 'ai00-salvo']) {
      expect(islandEngineModel(alias)).toBeUndefined()
    }
    expect(islandEngineModel('ai00s:deepseek-v4.1-flash')).toBe('ai00s:deepseek-v4.1-flash')
    expect(islandEngineModel('ai00-api')).toBe('ai00-api')
    expect(islandEngineModel('rwkv-local')).toBe('rwkv-local')
    for (const local of ['rwkv-local', 'local-model:spark-x2.6-4b-q8', 'gguf-local:C:/x.gguf']) {
      expect(isLocalEngineModel(local)).toBe(true)
    }
    for (const remote of ['ai00s:deepseek-v4.1-flash', 'ai00-api', 'model_1796153133017_0', '']) {
      expect(isLocalEngineModel(remote)).toBe(false)
    }
  })

  it('自然语言原文不能触发工具，中文辅助头不参与外语回退', () => {
    expect(resolveJevDecision({ ...base, text: '帮我搜搜', guess: { ...guess, semantic: dimension('qa') } }).hint).toBe('qa')
    // 未确认/低置信搜索不再直接判问答，交决策模型结合上下文判断。
    expect(decide({ semantic: dimension('search', 0.51) }).hint).toBe('model')
    expect(decide({ semantic: dimension('search', 0.89) }).hint).toBe('model')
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
      expect(decide({ semantic, lookup }).hint).toBe('model')
    }
    expect(decide({ semantic, completeness: undefined }).hint).toBe('model')
    expect(decide({ semantic: dimension('qa') }).hint).toBe('qa')
    expect(resolveJevDecision({ ...base, locale: 'en-US', guess: { ...guess, semantic, lookup: undefined } }).hint).toBe('search')
  })

  it('取消只处理本话题有待补充参数的请求', () => {
    const cancel = { ...guess, semantic: dimension('cancel') }
    expect(resolveJevDecision({ ...base, guess: cancel, pending: 'navigate' }).hint).toBe('cancel')
    expect(resolveJevDecision({ ...base, guess: cancel }).hint).toBe('qa')
    // 粗路由是工作台/动作却给出 cancel：按「信息不全的行动请求」追问（如「订机票」）。
    const actionCancel = { ...cancel, label: 'workbench' }
    expect(resolveJevDecision({ ...base, guess: actionCancel })).toMatchObject({ hint: 'clarify', reason: 'incomplete-action' })
    expect(resolveJevDecision({ ...base, guess: actionCancel, pending: 'navigate' }).hint).toBe('cancel')
  })

  it('CUA 路由头高置信时可纠正语义头的搜索/任务/低置信委托误判', () => {
    const cua = (confidence: number, label = 'cua') => dimension(label, confidence, ['other', 'cua'])
    const withCua = (patch: Partial<TextIntent>) => decide({ ...patch, cua_route: patch.cua_route })
    // 窗口任务被语义头判成高置信 search（且 lookup 确认 search）时，CUA 头优先。
    const search = { semantic: dimension('search', 0.95), lookup: dimension('search', 0.96, ['local', 'search']) }
    expect(withCua({ ...search, cua_route: cua(0.99) })).toMatchObject({ hint: 'desktop', reason: 'cua-route' })
    expect(withCua({ ...search, cua_route: cua(0.90) })).toMatchObject({ hint: 'desktop', reason: 'cua-route' })
    expect(withCua({ ...search, cua_route: cua(0.89) })).toMatchObject({ hint: 'search', reason: 'semantic-search' })
    expect(withCua({ ...search, cua_route: cua(0.99, 'other') })).toMatchObject({ hint: 'search', reason: 'semantic-search' })
    // 通用桌面操作被语义头判成低置信 tasks/projects 时归 desktop；高置信 navigate 保留。
    expect(withCua({ semantic: dimension('tasks', 0.73), cua_route: cua(0.99) }).hint).toBe('desktop')
    expect(withCua({ semantic: dimension('projects', 0.72), cua_route: cua(0.99) }).hint).toBe('desktop')
    expect(withCua({ semantic: dimension('navigate', 0.96), cua_route: cua(0.99) }).hint).toBe('navigate')
    // 低置信 clarify/qa/delegate/followup(new) 且 CUA 头高置信时归 desktop；高置信保留原语义。
    expect(withCua({ semantic: dimension('clarify', 0.40), cua_route: cua(0.99) }).hint).toBe('desktop')
    expect(withCua({ semantic: dimension('clarify', 0.90), cua_route: cua(0.99) }).hint).toBe('clarify')
    expect(withCua({ semantic: dimension('qa', 0.70), cua_route: cua(0.99) }).hint).toBe('desktop')
    expect(withCua({ semantic: dimension('qa', 0.95), cua_route: cua(0.99) }).hint).toBe('qa')
    expect(withCua({
      ...create, semantic: dimension('delegate', 0.50), continuation: continuation('new'), cua_route: cua(0.99),
    }).hint).toBe('desktop')
    expect(withCua({
      semantic: dimension('followup', 0.50), continuation: continuation('new'), cua_route: cua(0.99),
    }).hint).toBe('desktop')
    // 高置信续写与文档微调不被 CUA 头抢走。
    expect(withCua({
      semantic: dimension('followup', 0.95), continuation: continuation('followup'), cua_route: cua(0.99),
    })).toMatchObject({ hint: 'followup', taskId: task.id })
  })

  it('点名应用的窗口控制指令即使语义头低置信续写或续写矛盾也归桌面操作', () => {
    const cua = (confidence: number, label = 'cua') => dimension(label, confidence, ['other', 'cua'])
    const controlText = '把记事本当前的内容清空掉'
    const withText = (patch: Partial<TextIntent>) => resolveJevDecision({
      ...base, text: controlText, guess: { ...guess, ...patch },
    })
    // 语义低置信 followup + 续写头仍判 followup（此前会落到 clarify/uncertain-intent）。
    expect(withText({
      semantic: dimension('followup', 0.57), continuation: continuation('followup'), cua_route: cua(0.99),
    })).toMatchObject({ hint: 'desktop', reason: 'cua-route' })
    // 语义 followup 高置信但与续写头 new 冲突，且口令点名了桌面应用。
    expect(withText({
      semantic: dimension('followup', 0.95), continuation: continuation('new'), cua_route: cua(0.99),
    })).toMatchObject({ hint: 'desktop', reason: 'cua-route' })
    // 未点名应用的低置信 followup 仍按原逻辑追问。
    expect(resolveJevDecision({
      ...base, text: '这个词怎么解释',
      guess: { ...guess, semantic: dimension('followup', 0.57), continuation: continuation('followup'), cua_route: cua(0.99) },
    }).hint).toBe('clarify')
    // 高置信 followup 且续写一致时仍保留 followup（点名应用也不抢走）。
    expect(withText({
      semantic: dimension('followup', 0.95), continuation: continuation('followup'), cua_route: cua(0.99),
    })).toMatchObject({ hint: 'followup', taskId: task.id })
  })

  it('点名应用的粗路由动作请求在 CUA 路由头中等置信（≥0.70）也归桌面操作', () => {
    const appCua = (confidence: number, label = 'cua') => dimension(label, confidence, ['other', 'cua'])
    const appDecide = (text: string, coarse: string, confidence: number) => resolveJevDecision({
      ...base,
      text,
      guess: { ...guess, label: coarse, semantic: dimension('tasks', 0.52), cua_route: appCua(confidence) },
    })
    expect(appDecide('Chrome标签页列表里有哪些页面', 'action', 0.74)).toMatchObject({
      hint: 'desktop', reason: 'cua-route-app-mention',
    })
    expect(appDecide('在Excel里看看B列第三行的数值', 'workbench', 0.70).hint).toBe('desktop')
    // 未点名应用、置信不足、粗路由不是动作/工作台、或 route 头否决时都不放宽。
    expect(appDecide('帮我看看里面有哪些内容', 'action', 0.74).reason).not.toBe('cua-route-app-mention')
    expect(appDecide('Chrome标签页列表里有哪些页面', 'action', 0.69).reason).not.toBe('cua-route-app-mention')
    expect(appDecide('Chrome标签页列表里有哪些页面', 'chat', 0.80).reason).not.toBe('cua-route-app-mention')
    expect(resolveJevDecision({
      ...base,
      text: 'Chrome怎么清除缓存',
      guess: { ...guess, label: 'action', semantic: dimension('qa', 0.95), cua_route: appCua(0.92, 'other') },
    }).hint).toBe('qa')
  })

  it('语义头高置信判问答但点名应用且 CUA 路由头非常确定时，窗口读取仍归桌面', () => {
    const appCua = (confidence: number, label = 'cua') => dimension(label, confidence, ['other', 'cua'])
    const qaRoute = (text: string, semanticConfidence: number, routeConfidence: number, routeLabel = 'cua') =>
      resolveJevDecision({
        ...base,
        text,
        guess: { ...guess, label: 'chat', semantic: dimension('qa', semanticConfidence), cua_route: appCua(routeConfidence, routeLabel) },
      })
    // 实测「计算器现在显示什么数字」「计算器屏幕上显示的数字是什么」semantic=qa 高置信、cua_route=0.96~0.997 却被当闲聊。
    expect(qaRoute('计算器现在显示什么数字', 0.96, 0.96)).toMatchObject({ hint: 'desktop', reason: 'cua-route' })
    expect(qaRoute('计算器屏幕上显示的数字是什么', 0.99, 0.997)).toMatchObject({ hint: 'desktop', reason: 'cua-route' })
    // 路由头未到 0.95、未点名已知应用、知识问法或路由否决时保留问答。
    expect(qaRoute('计算器现在显示什么数字', 0.96, 0.94)).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
    expect(qaRoute('现在显示什么数字', 0.96, 0.99)).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
    expect(qaRoute('计算器怎么用', 0.96, 0.99)).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
    expect(qaRoute('计算器是什么软件', 0.96, 0.99)).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
    expect(qaRoute('Excel怎么冻结第一行', 0.99, 0.99, 'other')).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
  })

  it('CUA action 头高置信且点名应用：语义 qa 未到高置信、路由头误判 other 时也归桌面', () => {
    const action = (label: string, confidence: number) => dimension(label, confidence, ['read', 'write', 'control'])
    const route = (confidence: number, label = 'other') => dimension(label, confidence, ['other', 'cua'])
    const appTask = (text: string, qa: number, actionConfidence: number) => resolveJevDecision({
      ...base,
      text,
      guess: {
        ...guess, label: 'chat', semantic: dimension('qa', qa),
        cua_route: route(0.556), cua_action: action('read', actionConfidence),
      },
    })
    // 实测 JEV：semantic qa 0.862 / cua_route other 0.556 / cua_action read 0.9999，曾被当闲聊答出「没有权限」。
    expect(appTask('看一下，呃微信。微信窗口：Silent最后和我说什么？', 0.862, 0.9999))
      .toMatchObject({ hint: 'desktop', reason: 'cua-action-app-mention' })
    // 未点名应用、action 头不够确定、知识问法、语义 qa 高置信或概念问法都不抢走问答。
    expect(appTask('最后和我说什么？', 0.862, 0.9999)).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
    expect(appTask('看一下微信窗口 Silent 最后和我说什么', 0.862, 0.70)).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
    expect(appTask('微信怎么发朋友圈', 0.862, 0.9999)).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
    expect(appTask('看一下微信窗口 Silent 最后和我说什么', 0.95, 0.9999)).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
    expect(appTask('微信是什么', 0.862, 0.9999)).toMatchObject({ hint: 'qa', reason: 'semantic-chat' })
  })

  it('CUA action/args 提示头只在置信足够且维度有效时输出', () => {
    const action = (label: string, confidence: number) => dimension(label, confidence, ['read', 'write', 'control'])
    const args = (label: string, confidence: number) => dimension(label, confidence, ['complete', 'missing'])
    expect(cuaHeadsHint(undefined)).toEqual({})
    expect(cuaHeadsHint({ ...guess, cua_action: action('write', 0.98), cua_args: args('missing', 0.95) }))
      .toEqual({ action: 'write', args: 'missing' })
    expect(cuaHeadsHint({ ...guess, cua_action: action('write', 0.60), cua_args: args('missing', 0.70) })).toEqual({})
    expect(cuaHeadsHint({ ...guess, cua_args: args('missing', 0.86) })).toEqual({ args: 'missing' })
    expect(cuaHeadsHint({ ...guess, cua_args: args('missing', 0.80) })).toEqual({})
    expect(cuaHeadsHint({
      ...guess, cua_action: action('write', 0.99),
      cua_args: { label: 'missing', confidence: 0.99, probabilities: { missing: 0.99 } },
    })).toEqual({ action: 'write' })
    expect(cuaHeadsHint({ ...guess, cua_action: action('other', 0.99) })).toEqual({})
    expect(cuaHeadsHint({ ...guess, model_version: 'jev-zh-01b-r39', cua_action: action('write', 0.98) }))
      .toEqual({ action: 'write', modelVersion: 'jev-zh-01b-r39' })
  })
})

describe('matchWindowsByMention 未附窗口时按口令找窗口', () => {
  const windows = [
    { windowId: 'qq-1', title: 'QQ', processName: 'QQ.exe' },
    { windowId: 'wx-1', title: '微信', processName: 'Weixin.exe' },
    { windowId: 'cfg', title: '设置', processName: 'SystemSettings.exe' },
  ]

  it('支持语音拆字、中文名对进程名与大小写差异', () => {
    expect(matchWindowsByMention(windows, '那个你找一下R W K V，Q Q里面的群发一个')).toMatchObject({
      explicit: true,
      matches: [{ windowId: 'qq-1' }],
    })
    expect(matchWindowsByMention(windows, '到qq里面找一下').matches.map(w => w.windowId)).toEqual(['qq-1'])
    expect(matchWindowsByMention(windows, '嗯，在微信里找一下算法交流群').matches.map(w => w.windowId)).toEqual(['wx-1'])
    expect(matchWindowsByMention(windows, '去we chat发个消息').matches.map(w => w.windowId)).toEqual(['wx-1'])
  })

  it('点名了应用但窗口不存在时标记 explicit，避免误操作前台窗口', () => {
    const noQQ = windows.filter(w => w.windowId !== 'qq-1')
    expect(matchWindowsByMention(noQQ, '到QQ里面找一下')).toMatchObject({ matches: [], explicit: true })
    expect(matchWindowsByMention(noQQ, '找下飞书')).toMatchObject({ matches: [], explicit: true })
    // 没说任何应用/窗口名：不算显式指定，保留前台采集兜底。
    expect(matchWindowsByMention(windows, '点一下发送')).toMatchObject({ matches: [], explicit: false })
  })

  it('多个同名窗口自动挑主窗口，不把「QQ、QQ」丢给用户选', () => {
    const qqWindows = [
      { windowId: 'qq-chat', title: 'QQ', processName: 'QQ.exe', rect: { left: 0, top: 0, width: 520, height: 420 } },
      { windowId: 'qq-main', title: 'QQ', processName: 'QQ.exe', rect: { left: 0, top: 0, width: 1020, height: 760 } },
      { windowId: 'qq-chat2', title: 'QQ', processName: 'QQ.exe', rect: { left: 0, top: 0, width: 560, height: 440 } },
    ]
    expect(pickBestWindow(qqWindows, '到QQ里面找一下群发消息')?.windowId).toBe('qq-main')
    const wxWindows = [
      { windowId: 'wx-chat', title: '微信', processName: 'Weixin.exe', rect: { left: 0, top: 0, width: 400, height: 300 } },
      { windowId: 'wx-main', title: '微信', processName: 'Weixin.exe', rect: { left: 0, top: 0, width: 1200, height: 860 } },
    ]
    expect(pickBestWindow(wxWindows, '找下微信窗口然后找一下刘潇')?.windowId).toBe('wx-main')
    expect(pickBestWindow(wxWindows, '找下微信窗口')).toMatchObject({ windowId: 'wx-main' })
    expect(mentionedAppLabel('找下微信窗口然后找一下刘潇')).toBe('微信')
    expect(mentionedAppLabel('在滴答清单里看看这个月有哪些会议')).toBe('滴答清单')
    expect(mentionedAppLabel('用看图王看看这张照片的分辨率')).toBe('图片查看器')
    expect(mentionedAppLabel('打开那个文件夹')).toBeUndefined()
    expect(mentionedAppLabel('把文档全选复制')).toBeUndefined()
    expect(mentionedAppLabel('任务管理器窗口里现在显示了哪些进程')).toBe('任务管理器')
    expect(matchWindowsByMention([], '任务管理器窗口里现在显示了哪些进程')).toMatchObject({ matches: [], explicit: true })
    expect(mentionedAppLabel('任务计划程序窗口里有哪些任务')).toBe('任务计划程序')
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

describe('通用 inspect 教师应用', () => {
  it('任意进程可合成只读 inspect 应用，空进程不合成', () => {
    const app = genericInspectApp('chrome.exe', 'Chrome_WidgetWin_1')
    expect(app).toMatchObject({ id: 'inspect-chrome', verified: true })
    expect(isGenericInspectApp(app)).toBe(true)
    expect(app?.commands).toEqual([GENERIC_INSPECT_COMMAND])
    expect(genericInspectApp('')).toBeUndefined()
    expect(isGenericInspectApp(undefined)).toBe(false)
  })

  it('教师示范的 inspect 参数直接成为任务书示例参数，且不冒充已自测脚本', () => {
    const app = genericInspectApp('chrome.exe', 'Chrome_WidgetWin_1')!
    const note = formatWindowCliNote(
      'chrome.exe',
      'Chrome_WidgetWin_1',
      12096,
      264478,
      '看看Chrome当前标签页的标题是什么',
      'inspect',
      'read',
      { app, preferredArgs: { query: 'Tab', max_elements: 60, max_depth: 14 } },
    )
    expect(note).toContain('★ inspect')
    expect(note).toContain('"query":"Tab"')
    expect(note).toContain('"max_elements":60')
    expect(note).not.toContain('已通过自测')
  })

  it('共用宿主（ApplicationFrameHost）按窗口标题隔离，不同 UWP 应用不共用教师卡身份', () => {
    const calc = genericInspectApp('ApplicationFrameHost.exe', 'ApplicationFrameWindow', '计算器')
    const settings = genericInspectApp('ApplicationFrameHost.exe', 'ApplicationFrameWindow', '设置')
    const calcAgain = genericInspectApp('applicationframehost.exe', 'applicationframewindow', '计算器')
    expect(calc?.id).toMatch(/^inspect-applicationframehost-[0-9a-f]{8}$/)
    expect(settings?.id).toMatch(/^inspect-applicationframehost-[0-9a-f]{8}$/)
    expect(calc?.id).not.toBe(settings?.id)
    expect(calcAgain?.id).toBe(calc?.id)
    expect(calc?.name).toContain('计算器')
    // 文档标题取应用段：不同文档的同一应用仍共用一张教师卡
    const paint1 = genericInspectApp('ApplicationFrameHost.exe', 'ApplicationFrameWindow', '无标题 - 画图')
    const paint2 = genericInspectApp('ApplicationFrameHost.exe', 'ApplicationFrameWindow', '图1 - 画图')
    expect(paint1?.id).toBe(paint2?.id)
    expect(genericInspectApp('ApplicationFrameHost.exe', 'ApplicationFrameWindow')).toBeUndefined()
  })

  it('共用宿主软件档案按窗口标题应用段隔离，普通进程保持窗口类不变', () => {
    expect(profileWindowScope('chrome.exe', 'Chrome_WidgetWin_1', '任意标题')).toBe('Chrome_WidgetWin_1')
    expect(profileWindowScope('ApplicationFrameHost.exe', 'ApplicationFrameWindow', '计算器')).toBe('ApplicationFrameWindow#计算器')
    expect(profileWindowScope('ApplicationFrameHost.exe', 'ApplicationFrameWindow', '无标题 - 画图')).toBe('ApplicationFrameWindow#画图')
    expect(profileWindowScope('ApplicationFrameHost.exe', 'ApplicationFrameWindow', '')).toBe('ApplicationFrameWindow#shared')
  })

  it('共用宿主上的专用脚本不再按进程/窗口类命中其他 UWP 应用', () => {
    syncWindowCliOverrides([{
      id: 'calculator-display',
      name: '计算器',
      processes: ['applicationframehost.exe'],
      windowClasses: ['applicationframewindow'],
      commands: [{ name: 'inspect', risk: 'read', usage: 'inspect <query>', description: '计算器显示区' }],
    }])
    expect(findWindowCliApp('ApplicationFrameHost.exe', 'ApplicationFrameWindow')).toBeUndefined()
    syncWindowCliOverrides([])
  })

  it('写命令教师卡的脱敏 <文本> 占位在任务书里换回提取占位符', () => {
    const app = {
      id: 'notepad-type-last',
      name: 'Notepad 文本输入与复读',
      processes: ['notepad.exe'],
      commands: [{
        name: 'input-text', risk: 'write' as const, usage: 'input-text <text>', description: '在当前记事本文档输入文字',
      }],
      verified: false,
    }
    const note = formatWindowCliNote(
      'notepad.exe',
      'Notepad',
      30380,
      4393820,
      '在记事本里输入这行字：你好',
      'input-text',
      'write',
      { app, preferredArgs: { text: '<文本>' } },
    )
    expect(note).toContain('★ input-text')
    expect(note).toContain('<从用户指令提取text>')
    expect(note).not.toContain('"<文本>"')
    expect(note).toContain('写操作，需要你确认')
  })

  it('点名应用的窗口控制指令教师命中控制命令时优先推荐该命令（不被「内容」只读词面带回 inspect）', () => {
    const app = {
      id: 'notepad-type-last',
      name: 'Notepad 文本输入与复读',
      processes: ['notepad.exe'],
      commands: [
        { name: 'inspect', risk: 'read' as const, usage: 'inspect [query=文本编辑器]', description: '只读查看当前记事本文档' },
        { name: 'input-text', risk: 'write' as const, usage: 'input-text <text>', description: '在当前记事本文档输入文字' },
        { name: 'clear-document', risk: 'write' as const, usage: 'clear-document', description: '清空当前记事本文档编辑区' },
      ],
      verified: true,
    }
    const note = formatWindowCliNote(
      'notepad.exe',
      'Notepad',
      30380,
      4393820,
      '把记事本当前的内容清空掉',
      'clear-document',
      undefined,
      { app },
    )
    expect(note).toContain('★ clear-document')
    expect(note).toContain('推荐命令：clear-document（教师示范命中当前任务')
    expect(note).toContain('command: "clear-document", args: {}')
    expect(note).not.toContain('★ inspect')
  })

  it('计算器多命令应用：算术指令推荐 calculate，不被只读教师命令 inspect 或 clear-calculator 抢走', () => {
    const app = {
      id: 'applicationframehost-3cc345eb',
      name: '计算器算术计算 v7：先清除再逐键输入并核验结果',
      windowApp: '计算器',
      processes: ['applicationframehost.exe'],
      commands: [
        { name: 'clear-calculator', risk: 'navigate' as const, usage: 'clear-calculator', description: '点计算器的「清除」（C）按钮，并只读核验显示控件' },
        { name: 'inspect', risk: 'read' as const, usage: 'inspect [query=显示]', description: '只读核验计算器当前显示的1个结果控件，返回带窗口名与数字的紧凑标题' },
        { name: 'calculate', risk: 'write' as const, usage: 'calculate <expression>', description: '先点计算器「清除」（C），再依次按表达式中的数字、运算符和等号，最后只读核验显示值等于计算结果。' },
      ],
      verified: true,
    }
    const note = formatWindowCliNote(
      'ApplicationFrameHost.exe',
      'ApplicationFrameWindow',
      6004,
      200153496,
      '打开计算器窗口，然后计算一下七八九乘以一二三。',
      'inspect',
      undefined,
      { app },
    )
    expect(note).toContain('★ calculate')
    expect(note).toContain('推荐命令：calculate')
    expect(note).not.toContain('★ inspect')
    expect(note).not.toContain('★ clear-calculator')
  })

  it('点击/清除/滚动类指令识别为控制任务，写文本与只读不误判', () => {
    expect(isWindowCliControlInstruction('在计算器里点一下清除按钮')).toBe(true)
    expect(isWindowCliControlInstruction('把页面往下滚动')).toBe(true)
    expect(isWindowCliControlInstruction('把计算器上显示的结果擦掉')).toBe(true)
    expect(isWindowCliControlInstruction('把计算器屏幕清掉')).toBe(true)
    expect(isWindowCliControlInstruction('把设置窗口重置一下')).toBe(true)
    expect(isWindowCliControlInstruction('不要擦掉计算器显示')).toBe(false)
    expect(isWindowCliControlInstruction('在记事本里输入这行字：你好')).toBe(false)
    expect(isWindowCliControlInstruction('看看系统设置现在显示了什么')).toBe(false)
    expect(isWindowCliControlInstruction('不要清空列表，只读查看')).toBe(false)
  })

  it('写下/写入等写文本说法识别为写意图，否定约束仍按只读处理', () => {
    expect(inferWindowCliIntent('在记事本里写下：第二十轮测试')).toBe('write')
    expect(inferWindowCliIntent('在记事本里写入第二十轮测试')).toBe('write')
    expect(inferWindowCliIntent('把记事本内容改成：第二十轮测试')).toBe('write')
    expect(inferWindowCliIntent('不要写入任何内容，只读查看')).toBe('read')
    expect(inferWindowCliIntent('看看记事本里写了什么')).toBe('read')
  })

  it('新建/切换标签页与 Ctrl+T 识别为控制动作，否定与普通新建文档不误判', () => {
    expect(isWindowCliControlInstruction('在Chrome里新建一个标签页')).toBe(true)
    expect(isWindowCliControlInstruction('Chrome窗口里按Ctrl+T打开新标签页')).toBe(true)
    expect(isWindowCliControlInstruction('在Chrome里切换标签页')).toBe(true)
    expect(isWindowCliControlInstruction('在Chrome里再开一个新标签页')).toBe(true)
    expect(isWindowCliControlInstruction('Chrome里多开一个标签页')).toBe(true)
    expect(isWindowCliControlInstruction('Chrome里把当前这个标签页关闭')).toBe(true)
    expect(isWindowCliControlInstruction('把Chrome窗口关掉')).toBe(true)
    expect(isWindowCliControlInstruction('不要关闭标签页，只读查看')).toBe(false)
    expect(isWindowCliControlInstruction('Chrome现在开着几个标签页')).toBe(false)
    expect(isWindowCliControlInstruction('不要新建标签页，只读查看')).toBe(false)
    expect(isWindowCliControlInstruction('在记事本里新建一个文档')).toBe(false)
    expect(isWindowCliControlInstruction('在Chrome里刷新当前标签页')).toBe(true)
    expect(isWindowCliControlInstruction('Chrome窗口里按Ctrl+R重新加载页面')).toBe(true)
    expect(isWindowCliControlInstruction('不要刷新页面，只读查看')).toBe(false)
  })
})

describe('教师卡快速路由的应用点名与知识问法守卫', () => {
  it('口令点名的应用要与窗口 CLI 应用元数据对应', () => {
    expect(mentionMatchesApp('在记事本里写上：第四十一轮测试', 'notepad-type-last 记事本只读检查 notepad.exe')).toBe(true)
    expect(mentionMatchesApp('在记事本里写上：第四十一轮测试', 'chrome Chrome 标签页只读计数')).toBe(false)
    expect(mentionMatchesApp('把设置窗口里的项目列出来', 'applicationframehost-f3c259dd 系统设置只读摘要')).toBe(true)
    expect(mentionMatchesApp('把计算器上的数字清掉', 'applicationframehost-3cc345eb 计算器显示控件只读核验')).toBe(true)
  })

  it('知识/教程问法被识别，避免教师卡快速路由误判', () => {
    expect(isKnowledgeQuestion('记事本怎么清空内容')).toBe(true)
    expect(isKnowledgeQuestion('如何把计算器里的记录删掉')).toBe(true)
    expect(isKnowledgeQuestion('计算器屏幕上显示的是什么')).toBe(false)
    expect(isKnowledgeQuestion('在记事本里写上：第四十一轮测试')).toBe(false)
  })

  it('界面读数里的「是什么东西」不算知识问法，概念问法仍拦截', () => {
    expect(isKnowledgeQuestion('画图窗口现在画的是什么东西')).toBe(false)
    expect(isKnowledgeQuestion('窗口里显示的是什么东西')).toBe(false)
    expect(isKnowledgeQuestion('区块链是什么东西')).toBe(true)
  })
})

describe('命令语义锚点（由目录描述通用派生，不按单个应用硬编码）', () => {
  const calculator = {
    id: 'applicationframehost-3cc345eb',
    name: '计算器算术计算 v7：先清除再逐键输入并核验结果',
    windowApp: '计算器',
    processes: ['applicationframehost.exe'],
    commands: [
      { name: 'clear-calculator', risk: 'navigate' as const, usage: 'clear-calculator', description: '点计算器的「清除」（C）按钮，并只读核验显示控件' },
      { name: 'inspect', risk: 'read' as const, usage: 'inspect [query=显示]', description: '只读核验计算器当前显示的1个结果控件，返回带窗口名与数字的紧凑标题' },
      { name: 'calculate', risk: 'write' as const, usage: 'calculate <expression>', description: '先点计算器「清除」（C），再依次按表达式中的数字、运算符和等号，最后只读核验显示值等于计算结果。' },
    ],
  }
  const [clearCommand, inspectCommand, calculateCommand] = calculator.commands

  it('应用名不算动作证据：计算类指令不匹配 clear-calculator，清空类指令匹配', () => {
    expect(commandSemantics('打开计算器，然后在计算器上按上七八九乘以四五六等于多少。', clearCommand, calculator).matched).toBe(false)
    expect(commandSemantics('打开计算器窗口，然后计算一下七八九乘以一二三。', clearCommand, calculator).matched).toBe(false)
    expect(commandSemantics('把计算器上的结果清掉', clearCommand, calculator).matched).toBe(true)
    expect(commandSemantics('在计算器里点一下 5 按钮', clearCommand, calculator).matched).toBe(false)
  })

  it('计算命令与算术指令有语义锚点，清空指令优先 clear 而非 calculate', () => {
    expect(commandSemantics('打开计算器窗口，然后计算一下七八九乘以一二三。', calculateCommand, calculator).matched).toBe(true)
    const clearScore = commandSemantics('把计算器上的结果清掉', clearCommand, calculator).score
    const calcScore = commandSemantics('把计算器上的结果清掉', calculateCommand, calculator).score
    expect(clearScore).toBeGreaterThan(calcScore)
  })

  it('同应用多命令按命令描述语义推荐命令；无锚点时不猜', () => {
    expect(pickWindowCliCommand(calculator, '打开计算器窗口，然后计算一下七八九乘以一二三。')?.name).toBe('calculate')
    expect(pickWindowCliCommand(calculator, '把计算器上的结果清掉')?.name).toBe('clear-calculator')
    expect(pickWindowCliCommand(calculator, '打开计算器')).toBeUndefined()
  })

  it('标签页命令按目录描述区分新建/刷新/下一个，方向互斥', () => {
    const chrome = {
      id: 'chrome',
      name: 'Chrome 标签页切换',
      processes: ['chrome.exe'],
      commands: [
        { name: 'inspect', risk: 'read' as const, usage: 'inspect <query>', description: '只读标签页计数，明确返回窗口名称、TabItem 数量和标题。' },
        { name: 'new-tab', risk: 'write' as const, usage: 'new-tab', description: '在 Chrome 中按 Ctrl+T 新建标签页' },
        { name: 'next-tab', risk: 'write' as const, usage: 'next-tab', description: '向 Chrome 窗口发送 Ctrl+Tab 切换到下一个标签页，并返回切换前后选中标题。' },
        { name: 'reload-tab', risk: 'write' as const, usage: 'reload-tab [title=]', description: '在 Chrome 当前激活标签页按下 Ctrl+R 并读取刷新后的页面状态' },
      ],
    }
    const [inspect, newTab, nextTab, reloadTab] = chrome.commands
    expect(commandSemantics('在Chrome里新建一个标签页', newTab, chrome).matched).toBe(true)
    expect(commandSemantics('在Chrome里新建一个标签页', reloadTab, chrome).matched).toBe(false)
    expect(commandSemantics('在Chrome里刷新当前标签页', reloadTab, chrome).matched).toBe(true)
    expect(commandSemantics('在Chrome里刷新当前标签页', newTab, chrome).matched).toBe(false)
    expect(commandSemantics('在Chrome里切换到下一个标签页', nextTab, chrome).matched).toBe(true)
    expect(commandSemantics('在Chrome里切换到下一个标签页', newTab, chrome).matched).toBe(false)
    expect(commandSemantics('在Chrome里新建一个标签页', inspect, chrome).matched).toBe(false)
  })
})

describe('通用 inspect 引文快速验收只接受纯只读轨迹', () => {
  const inspectOk = { tool: 'window_cli', ok: true, windowCliCommand: 'inspect' }

  it('只读任务且全部 window_cli 调用都是成功的 inspect 才放行', () => {
    expect(isGroundedInspectOnly('看看Chrome当前标签页标题', [inspectOk])).toBe(true)
    expect(isGroundedInspectOnly('看看Chrome当前标签页标题', [inspectOk, { ...inspectOk }])).toBe(true)
  })

  it('控制/写任务即使只剩 inspect 成功调用也不能凭引文验收', () => {
    expect(isGroundedInspectOnly('在Chrome窗口里按下Ctrl+W关闭当前标签页', [inspectOk])).toBe(false)
    expect(isGroundedInspectOnly('在Chrome里新建一个标签页', [inspectOk])).toBe(false)
    expect(isGroundedInspectOnly('在记事本里输入：你好', [inspectOk])).toBe(false)
  })

  it('含失败或被拒的非 inspect 调用、或没有任何成功的 inspect，都不算纯只读', () => {
    expect(isGroundedInspectOnly('看看Chrome当前标签页标题', [
      inspectOk,
      { tool: 'window_cli', ok: false, windowCliCommand: 'close-tab' },
    ])).toBe(false)
    expect(isGroundedInspectOnly('看看Chrome当前标签页标题', [
      inspectOk,
      { tool: 'window_cli', ok: true, windowCliCommand: 'read' },
    ])).toBe(false)
    expect(isGroundedInspectOnly('看看Chrome当前标签页标题', [
      { tool: 'window_cli', ok: false, windowCliCommand: 'inspect' },
    ])).toBe(false)
    expect(isGroundedInspectOnly('看看Chrome当前标签页标题', [])).toBe(false)
  })
})
